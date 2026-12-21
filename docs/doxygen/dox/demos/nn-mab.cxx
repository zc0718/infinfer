// nn-mab.cxx -- APP-F1: a neural contextual bandit over public Treasury yields.
//
// Three arms are simplified carry-plus-duration returns for cash, a 2-year
// Treasury, and a 10-year Treasury. Six normalised yield-curve features enter a
// 6 -> 6 -> 3 graph; its forward pass predicts the next-day reward of each arm.
// A deterministic UCB rule chooses an arm, the realised reward is written into a
// one-arm target, backward computes the gradients, and one STEP updates the 63
// graph parameters. The plant/broker and the chosen arm are application code.
//
// Usage: nn-mab <treasury_yields.csv> <output-dir>
// The CSV is the public U.S. Treasury daily par yield curve, normalised to
// `Date,3 Mo,2 Yr,10 Yr` by docs/sphinx/scripts/nn_mab_case/run_case.py.
#include <infinfer/infinfer.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

enum {
    MAB_X = 0,
    MAB_W1 = 1,
    MAB_Z1 = 2,
    MAB_H = 3,
    MAB_W2 = 4,
    MAB_Y0 = 5,
    MAB_B2 = 6,
    MAB_Y = 7,
    MAB_T = 8,
    MAB_NEGT = 9,
    MAB_M1 = 10,
    MAB_DIFF = 11,
    MAB_SQ = 12,
    MAB_LOSS = 13,
    MAB_SLOT_COUNT = 14
};

constexpr uint32_t kWarmup = 22U;
constexpr double kRewardScale = 1000.0;
constexpr double kUcbC = 0.2;
constexpr float kLearningRate = 0.05F;
constexpr float kInitScale = 0.5F;
constexpr uint32_t kInitSeed = 1U;
constexpr uint32_t kArmCount = 3U;

static const infr_graph_slot kMabSlots[MAB_SLOT_COUNT] = {
    {.elem_count = 7, .rows = 1, .cols = 7, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
    {.elem_count = 42, .rows = 6, .cols = 7, .is_parameter = 1, .dtype = INFR_DTYPE_F32},
    {.elem_count = 6, .rows = 1, .cols = 6, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
    {.elem_count = 6, .rows = 1, .cols = 6, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
    {.elem_count = 18, .rows = 3, .cols = 6, .is_parameter = 1, .dtype = INFR_DTYPE_F32},
    {.elem_count = 3, .rows = 1, .cols = 3, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
    {.elem_count = 3, .rows = 1, .cols = 3, .is_parameter = 1, .dtype = INFR_DTYPE_F32},
    {.elem_count = 3, .rows = 1, .cols = 3, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
    {.elem_count = 3, .rows = 1, .cols = 3, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
    {.elem_count = 3, .rows = 1, .cols = 3, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
    {.elem_count = 3, .rows = 1, .cols = 3, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
    {.elem_count = 3, .rows = 1, .cols = 3, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0, .dtype = INFR_DTYPE_F32},
};

static const uint32_t kFc1In[2] = {MAB_X, MAB_W1};
static const uint32_t kZ1Out[1] = {MAB_Z1};
static const uint32_t kTanhIn[1] = {MAB_Z1};
static const uint32_t kHOut[1] = {MAB_H};
static const uint32_t kFc2In[2] = {MAB_H, MAB_W2};
static const uint32_t kY0Out[1] = {MAB_Y0};
static const uint32_t kBiasIn[2] = {MAB_Y0, MAB_B2};
static const uint32_t kYOut[1] = {MAB_Y};
static const uint32_t kNegTIn[2] = {MAB_T, MAB_M1};
static const uint32_t kNegTOut[1] = {MAB_NEGT};
static const uint32_t kDiffIn[2] = {MAB_Y, MAB_NEGT};
static const uint32_t kDiffOut[1] = {MAB_DIFF};
static const uint32_t kSqIn[2] = {MAB_DIFF, MAB_DIFF};
static const uint32_t kSqOut[1] = {MAB_SQ};
static const uint32_t kLossIn[1] = {MAB_SQ};
static const uint32_t kLossOut[1] = {MAB_LOSS};

static const infr_graph_node kMabNodes[8] = {
    {.op = "fc", .inputs = kFc1In, .input_count = 2, .outputs = kZ1Out, .output_count = 1},
    {.op = "tanh", .inputs = kTanhIn, .input_count = 1, .outputs = kHOut, .output_count = 1},
    {.op = "fc", .inputs = kFc2In, .input_count = 2, .outputs = kY0Out, .output_count = 1},
    {.op = "add", .inputs = kBiasIn, .input_count = 2, .outputs = kYOut, .output_count = 1},
    {.op = "scale", .inputs = kNegTIn, .input_count = 2, .outputs = kNegTOut, .output_count = 1},
    {.op = "add", .inputs = kDiffIn, .input_count = 2, .outputs = kDiffOut, .output_count = 1},
    {.op = "mul", .inputs = kSqIn, .input_count = 2, .outputs = kSqOut, .output_count = 1},
    {.op = "sum", .inputs = kLossIn, .input_count = 1, .outputs = kLossOut, .output_count = 1},
};

struct YieldRow {
    std::string date;
    double y3;
    double y2;
    double y10;
};

struct MabGraph {
    double state_storage[80];
    double act_storage[160];
    infr_state_region state;
    infr_activation_region activation;
    infr_graph graph;
};

struct PolicyResult {
    double terminal_wealth;
    double max_drawdown;
    uint32_t picks[kArmCount];
};

struct WealthResult {
    double terminal_wealth;
    double max_drawdown;
};

static double clampf(double value, double low, double high)
{
    if (value < low) {
        return low;
    }
    if (value > high) {
        return high;
    }
    return value;
}

static std::string trim_field(const std::string& field)
{
    size_t first = 0U;
    size_t last = field.size();
    while (first < last && (field[first] == ' ' || field[first] == '"' || field[first] == '\t')) {
        ++first;
    }
    while (last > first && (field[last - 1U] == ' ' || field[last - 1U] == '"' || field[last - 1U] == '\t' ||
                            field[last - 1U] == '\r')) {
        --last;
    }
    return field.substr(first, last - first);
}

static bool parse_number(const std::string& field, double* out)
{
    const std::string text = trim_field(field);
    if (text.empty()) {
        return false;
    }
    char* end = nullptr;
    const double value = std::strtod(text.c_str(), &end);
    if (end == text.c_str() || !std::isfinite(value)) {
        return false;
    }
    *out = value / 100.0; /* Treasury CSV stores percent. */
    return true;
}

static bool load_rows(const char* path, std::vector<YieldRow>* rows)
{
    std::ifstream stream(path);
    if (!stream.good()) {
        return false;
    }
    std::string line;
    bool header = true;
    while (std::getline(stream, line)) {
        if (trim_field(line).empty() || line[0] == '#') {
            continue;
        }
        if (header) {
            header = false;
            continue;
        }
        const size_t p1 = line.find(',');
        const size_t p2 = p1 == std::string::npos ? p1 : line.find(',', p1 + 1U);
        const size_t p3 = p2 == std::string::npos ? p2 : line.find(',', p2 + 1U);
        if (p1 == std::string::npos || p2 == std::string::npos || p3 == std::string::npos) {
            return false;
        }
        YieldRow row{};
        row.date = trim_field(line.substr(0U, p1));
        if (!parse_number(line.substr(p1 + 1U, p2 - p1 - 1U), &row.y3) ||
            !parse_number(line.substr(p2 + 1U, p3 - p2 - 1U), &row.y2) ||
            !parse_number(line.substr(p3 + 1U), &row.y10)) {
            return false;
        }
        rows->push_back(row);
    }
    return rows->size() > kWarmup + 16U;
}

static void arm_returns(const YieldRow& previous, const YieldRow& current, double out[kArmCount])
{
    constexpr double kDuration2Y = 1.9;
    constexpr double kDuration10Y = 7.5;
    out[0] = previous.y3 / 252.0;
    out[1] = previous.y2 / 252.0 - kDuration2Y * (current.y2 - previous.y2);
    out[2] = previous.y10 / 252.0 - kDuration10Y * (current.y10 - previous.y10);
}

static void build_features(const std::vector<YieldRow>& rows, size_t t, float x[7])
{
    const YieldRow& current = rows[t - 1U];
    const double d1_10 = t >= 2U ? current.y10 - rows[t - 2U].y10 : 0.0;
    const double d5_10 = t >= 6U ? current.y10 - rows[t - 6U].y10 : 0.0;
    const double d1_2 = t >= 2U ? current.y2 - rows[t - 2U].y2 : 0.0;
    double volatility = 0.0;
    if (t >= kWarmup) {
        double differences[20];
        double mean = 0.0;
        for (size_t i = 0U; i < 20U; ++i) {
            const size_t idx = t - 20U + i;
            differences[i] = rows[idx].y10 - rows[idx - 1U].y10;
            mean += differences[i];
        }
        mean /= 20.0;
        double variance = 0.0;
        for (size_t i = 0U; i < 20U; ++i) {
            const double delta = differences[i] - mean;
            variance += delta * delta;
        }
        volatility = std::sqrt(variance / 20.0);
    }
    const double features[6] = {
        (current.y10 - current.y3) / 0.02,
        (current.y10 - current.y2) / 0.01,
        d1_10 / 0.002,
        d5_10 / 0.005,
        d1_2 / 0.002,
        volatility / 0.002,
    };
    for (uint32_t i = 0U; i < 6U; ++i) {
        x[i] = static_cast<float>(clampf(features[i], -4.0, 4.0));
    }
    x[6] = 1.0F;
}

static int mab_init(MabGraph* mab, uint32_t seed)
{
    memset(mab, 0, sizeof(*mab));
    infr_status status = infr_state_init(&mab->state, mab->state_storage, sizeof mab->state_storage);
    if (status != INFR_OK) {
        return static_cast<int>(status);
    }
    status = infr_activation_init(&mab->activation, mab->act_storage, sizeof mab->act_storage);
    if (status != INFR_OK) {
        return static_cast<int>(status);
    }
    status = infr_graph_init(&mab->graph, INFR_GRAPH_STEP, kMabSlots, MAB_SLOT_COUNT, kMabNodes, 8U,
                             nullptr, &mab->activation, &mab->state);
    if (status != INFR_OK) {
        return static_cast<int>(status);
    }
    const uint32_t trainable[3] = {MAB_W1, MAB_W2, MAB_B2};
    status = infr_graph_set_trainable(&mab->graph, trainable, 3U);
    if (status != INFR_OK) {
        return static_cast<int>(status);
    }
    status = infr_state_seal(&mab->state);
    if (status != INFR_OK) {
        return static_cast<int>(status);
    }
    uint32_t lcg = seed;
    const uint32_t params[3] = {MAB_W1, MAB_W2, MAB_B2};
    for (uint32_t k = 0U; k < 3U; ++k) {
        const uint32_t slot = params[k];
        float* weights = static_cast<float*>(infr_graph_slot_data(&mab->graph, slot));
        for (uint32_t i = 0U; i < kMabSlots[slot].elem_count; ++i) {
            lcg = lcg * 1664525U + 1013904223U;
            weights[i] = (static_cast<float>((lcg >> 16U) & 0x3FFU) / 1024.0F - 0.5F) * kInitScale;
        }
    }
    static_cast<float*>(infr_graph_slot_data(&mab->graph, MAB_M1))[0] = -1.0F;
    return 0;
}

static int mab_forward(MabGraph* mab, const float x[7], float pred[kArmCount])
{
    float* input = static_cast<float*>(infr_graph_slot_data(&mab->graph, MAB_X));
    if (input == nullptr) {
        return -1;
    }
    memcpy(input, x, 7U * sizeof(float));
    const infr_status status = infr_graph_forward(&mab->graph);
    if (status != INFR_OK) {
        return static_cast<int>(status);
    }
    const float* output = static_cast<const float*>(infr_graph_slot_data(&mab->graph, MAB_Y));
    if (output == nullptr) {
        return -1;
    }
    memcpy(pred, output, kArmCount * sizeof(float));
    return 0;
}

static int mab_learn(MabGraph* mab, const float pred[kArmCount], uint32_t arm, double reward, float learning_rate)
{
    float* target = static_cast<float*>(infr_graph_slot_data(&mab->graph, MAB_T));
    if (target == nullptr) {
        return -1;
    }
    memcpy(target, pred, kArmCount * sizeof(float));
    target[arm] = static_cast<float>(reward * kRewardScale);
    /* The first forward produced the prediction before the realised reward was
     * known. Write the target and run the small graph once more so the stored
     * loss/diff activations match this target before the reverse pass reads
     * them; without this rerun the backward sees the previous target. */
    infr_status status = infr_graph_forward(&mab->graph);
    if (status != INFR_OK) {
        return static_cast<int>(status);
    }
    float* seed = static_cast<float*>(infr_graph_grad_data(&mab->graph, MAB_LOSS));
    if (seed == nullptr) {
        return -1;
    }
    seed[0] = 1.0F;
    status = infr_graph_backward(&mab->graph);
    if (status != INFR_OK) {
        return static_cast<int>(status);
    }
    status = infr_graph_step(&mab->graph, learning_rate);
    if (status != INFR_OK) {
        return static_cast<int>(status);
    }
    return 0;
}

static uint32_t select_neural(const float pred[kArmCount], const uint32_t counts[kArmCount], uint32_t total,
                              bool use_ucb, double ucb_c)
{
    double best_score = -HUGE_VAL;
    uint32_t best_arm = 0U;
    for (uint32_t arm = 0U; arm < kArmCount; ++arm) {
        double score = static_cast<double>(pred[arm]);
        if (use_ucb) {
            score += ucb_c * std::sqrt(std::log(static_cast<double>(total) + 2.0) /
                                       (static_cast<double>(counts[arm]) + 1.0));
        }
        if (score > best_score) {
            best_score = score;
            best_arm = arm;
        }
    }
    return best_arm;
}

static void update_wealth(double reward, double* wealth, double* peak, double* max_drawdown)
{
    *wealth *= 1.0 + reward;
    if (*wealth > *peak) {
        *peak = *wealth;
    }
    const double drawdown = (*peak - *wealth) / *peak;
    if (drawdown > *max_drawdown) {
        *max_drawdown = drawdown;
    }
}

static int run_neural(const std::vector<YieldRow>& rows, bool use_ucb, uint32_t seed, PolicyResult* out,
                      FILE* trace)
{
    MabGraph mab{};
    const int init = mab_init(&mab, seed);
    if (init != 0) {
        return init;
    }
    uint32_t counts[kArmCount] = {0U, 0U, 0U};
    uint32_t total = 0U;
    double wealth = 1.0;
    double peak = 1.0;
    double max_drawdown = 0.0;
    memset(out->picks, 0, sizeof(out->picks));
    for (size_t t = kWarmup; t < rows.size(); ++t) {
        float x[7];
        build_features(rows, t, x);
        float pred[kArmCount];
        if (mab_forward(&mab, x, pred) != 0) {
            return -1;
        }
        const uint32_t arm = select_neural(pred, counts, total, use_ucb, kUcbC);
        double returns[kArmCount];
        arm_returns(rows[t - 1U], rows[t], returns);
        const double reward = returns[arm];
        if (mab_learn(&mab, pred, arm, reward, kLearningRate) != 0) {
            return -1;
        }
        counts[arm] += 1U;
        out->picks[arm] += 1U;
        total += 1U;
        update_wealth(reward, &wealth, &peak, &max_drawdown);
        if (trace != nullptr) {
            fprintf(trace, "%s,%u,%.8f,%.8f,%.8f,%.8f,%.8f\n", rows[t].date.c_str(),
                    static_cast<unsigned>(arm), reward, wealth, static_cast<double>(pred[0]),
                    static_cast<double>(pred[1]), static_cast<double>(pred[2]));
        }
    }
    out->terminal_wealth = wealth;
    out->max_drawdown = max_drawdown;
    return 0;
}

static int run_tabular(const std::vector<YieldRow>& rows, PolicyResult* out)
{
    double mean[kArmCount] = {0.0, 0.0, 0.0};
    uint32_t counts[kArmCount] = {0U, 0U, 0U};
    uint32_t total = 0U;
    double wealth = 1.0;
    double peak = 1.0;
    double max_drawdown = 0.0;
    memset(out->picks, 0, sizeof(out->picks));
    for (size_t t = kWarmup; t < rows.size(); ++t) {
        double best_score = -HUGE_VAL;
        uint32_t arm = 0U;
        for (uint32_t i = 0U; i < kArmCount; ++i) {
            const double score = mean[i] + kUcbC * std::sqrt(std::log(static_cast<double>(total) + 2.0) /
                                                               (static_cast<double>(counts[i]) + 1.0));
            if (score > best_score) {
                best_score = score;
                arm = i;
            }
        }
        double returns[kArmCount];
        arm_returns(rows[t - 1U], rows[t], returns);
        const double reward = returns[arm];
        counts[arm] += 1U;
        total += 1U;
        mean[arm] += (reward * kRewardScale - mean[arm]) / static_cast<double>(counts[arm]);
        out->picks[arm] += 1U;
        update_wealth(reward, &wealth, &peak, &max_drawdown);
    }
    out->terminal_wealth = wealth;
    out->max_drawdown = max_drawdown;
    return 0;
}

static void run_fixed(const std::vector<YieldRow>& rows, uint32_t fixed_arm, WealthResult* out)
{
    double wealth = 1.0;
    double peak = 1.0;
    double max_drawdown = 0.0;
    for (size_t t = kWarmup; t < rows.size(); ++t) {
        double returns[kArmCount];
        arm_returns(rows[t - 1U], rows[t], returns);
        update_wealth(returns[fixed_arm], &wealth, &peak, &max_drawdown);
    }
    out->terminal_wealth = wealth;
    out->max_drawdown = max_drawdown;
}

static void run_equal_weight(const std::vector<YieldRow>& rows, WealthResult* out)
{
    double wealth = 1.0;
    double peak = 1.0;
    double max_drawdown = 0.0;
    for (size_t t = kWarmup; t < rows.size(); ++t) {
        double returns[kArmCount];
        arm_returns(rows[t - 1U], rows[t], returns);
        const double average = (returns[0] + returns[1] + returns[2]) / 3.0;
        update_wealth(average, &wealth, &peak, &max_drawdown);
    }
    out->terminal_wealth = wealth;
    out->max_drawdown = max_drawdown;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc != 3) {
        fprintf(stderr, "usage: %s <treasury_yields.csv> <output-dir>\n", argv[0]);
        return 2;
    }
    if (infr_kernel_init() != INFR_OK) {
        fprintf(stderr, "nn-mab: infr_kernel_init failed\n");
        return 1;
    }
    if (infr_kernel_set_tier(INFR_TIER_SCALAR) != INFR_OK) {
        fprintf(stderr, "nn-mab: infr_kernel_set_tier failed\n");
        return 1;
    }
    std::vector<YieldRow> rows;
    if (!load_rows(argv[1], &rows)) {
        fprintf(stderr, "nn-mab: cannot read yield data from %s\n", argv[1]);
        return 1;
    }
    char matrix_path[1024];
    char trace_path[1024];
    if (snprintf(matrix_path, sizeof matrix_path, "%s/mab_matrix.csv", argv[2]) >= static_cast<int>(sizeof matrix_path) ||
        snprintf(trace_path, sizeof trace_path, "%s/mab_trace.csv", argv[2]) >= static_cast<int>(sizeof trace_path)) {
        return 1;
    }
    FILE* matrix = fopen(matrix_path, "wb");
    FILE* trace = fopen(trace_path, "wb");
    if (matrix == nullptr || trace == nullptr) {
        if (matrix != nullptr) {
            fclose(matrix);
        }
        if (trace != nullptr) {
            fclose(trace);
        }
        fprintf(stderr, "nn-mab: cannot write output under %s\n", argv[2]);
        return 1;
    }
    fputs("policy,terminal_wealth,max_drawdown_pct,share_cash,share_2y,share_10y\n", matrix);
    fputs("date,arm,reward,wealth,pred_cash,pred_2y,pred_10y\n", trace);

    PolicyResult neural_ucb{};
    PolicyResult neural_greedy{};
    PolicyResult tabular_ucb{};
    if (run_neural(rows, true, kInitSeed, &neural_ucb, trace) != 0 ||
        run_neural(rows, false, kInitSeed, &neural_greedy, nullptr) != 0 || run_tabular(rows, &tabular_ucb) != 0) {
        fclose(matrix);
        fclose(trace);
        fprintf(stderr, "nn-mab: graph evaluation failed\n");
        return 1;
    }
    WealthResult equal_weight{};
    WealthResult fixed[kArmCount];
    run_equal_weight(rows, &equal_weight);
    for (uint32_t arm = 0U; arm < kArmCount; ++arm) {
        run_fixed(rows, arm, &fixed[arm]);
    }
    double best_fixed_wealth = fixed[0].terminal_wealth;
    double best_fixed_maxdd = fixed[0].max_drawdown;
    for (uint32_t arm = 1U; arm < kArmCount; ++arm) {
        if (fixed[arm].terminal_wealth > best_fixed_wealth) {
            best_fixed_wealth = fixed[arm].terminal_wealth;
            best_fixed_maxdd = fixed[arm].max_drawdown;
        }
    }

    const double steps = static_cast<double>(rows.size() - kWarmup);
    fprintf(matrix, "neural_ucb,%.8f,%.8f,%.8f,%.8f,%.8f\n", neural_ucb.terminal_wealth,
            neural_ucb.max_drawdown * 100.0, static_cast<double>(neural_ucb.picks[0]) / steps,
            static_cast<double>(neural_ucb.picks[1]) / steps, static_cast<double>(neural_ucb.picks[2]) / steps);
    fprintf(matrix, "neural_greedy,%.8f,%.8f,%.8f,%.8f,%.8f\n", neural_greedy.terminal_wealth,
            neural_greedy.max_drawdown * 100.0, static_cast<double>(neural_greedy.picks[0]) / steps,
            static_cast<double>(neural_greedy.picks[1]) / steps, static_cast<double>(neural_greedy.picks[2]) / steps);
    fprintf(matrix, "tabular_ucb,%.8f,%.8f,%.8f,%.8f,%.8f\n", tabular_ucb.terminal_wealth,
            tabular_ucb.max_drawdown * 100.0, static_cast<double>(tabular_ucb.picks[0]) / steps,
            static_cast<double>(tabular_ucb.picks[1]) / steps, static_cast<double>(tabular_ucb.picks[2]) / steps);
    fprintf(matrix, "equal_weight,%.8f,%.8f,0,0,0\n", equal_weight.terminal_wealth, equal_weight.max_drawdown * 100.0);
    for (uint32_t arm = 0U; arm < kArmCount; ++arm) {
        const char* names[kArmCount] = {"fixed_cash", "fixed_2y", "fixed_10y"};
        fprintf(matrix, "%s,%.8f,%.8f,0,0,0\n", names[arm], fixed[arm].terminal_wealth,
                fixed[arm].max_drawdown * 100.0);
    }
    fprintf(matrix, "best_fixed_hindsight,%.8f,%.8f,0,0,0\n", best_fixed_wealth, best_fixed_maxdd * 100.0);
    fclose(matrix);
    fclose(trace);

    printf("nn-mab: rows=%zu warmup=%u evaluated=%.0f reward_scale=%.0f ucb_c=%.2f lr=%.3f\n", rows.size(),
           static_cast<unsigned>(kWarmup), steps, kRewardScale, kUcbC, static_cast<double>(kLearningRate));
    printf("neural_ucb terminal_wealth=%.6f max_drawdown_pct=%.4f picks=%u/%u/%u\n", neural_ucb.terminal_wealth,
           neural_ucb.max_drawdown * 100.0, neural_ucb.picks[0], neural_ucb.picks[1], neural_ucb.picks[2]);
    printf("neural_greedy terminal_wealth=%.6f max_drawdown_pct=%.4f picks=%u/%u/%u\n",
           neural_greedy.terminal_wealth, neural_greedy.max_drawdown * 100.0, neural_greedy.picks[0],
           neural_greedy.picks[1], neural_greedy.picks[2]);
    printf("tabular_ucb terminal_wealth=%.6f max_drawdown_pct=%.4f picks=%u/%u/%u\n", tabular_ucb.terminal_wealth,
           tabular_ucb.max_drawdown * 100.0, tabular_ucb.picks[0], tabular_ucb.picks[1], tabular_ucb.picks[2]);
    printf("equal_weight terminal_wealth=%.6f max_drawdown_pct=%.4f\n", equal_weight.terminal_wealth,
           equal_weight.max_drawdown * 100.0);
    for (uint32_t arm = 0U; arm < kArmCount; ++arm) {
        const char* names[kArmCount] = {"fixed_cash", "fixed_2y", "fixed_10y"};
        printf("%s terminal_wealth=%.6f max_drawdown_pct=%.4f\n", names[arm], fixed[arm].terminal_wealth,
               fixed[arm].max_drawdown * 100.0);
    }
    printf("best_fixed_hindsight terminal_wealth=%.6f max_drawdown_pct=%.4f\n", best_fixed_wealth,
           best_fixed_maxdd * 100.0);
    return 0;
}
