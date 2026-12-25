// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file host_loop_min.cpp
 *
 * @brief [en] Structure class F (`host_orchestration`) minimum example: a toy
 *            tokenizer, a greedy sampler and a 3-step decode loop around one
 *            fixed static graph (`matmul`), driven only through the
 *            public tensor-level API.
 * @brief [zh] 结构 F 类（`host_orchestration`）最小示例：围绕一张固定静态图
 *            （`matmul`）的玩具分词器、贪心采样器与 3 步 decode 循环，
 *            全程只走公开的 tensor 级接口。
 *
 * @note [en] **Host contract.** Everything that orchestrates is the host's job,
 *            and lives in this example layer (`test_package`), never in the
 *            library ABI or the graph vocabulary:
 *            - input preprocessing: `host_tokenize` maps prompt words to ids and
 *              refuses an unknown word before any graph is opened;
 *              `host_fill_input` derives each step's input tensor from the host
 *              loop state.
 *            - sampling: `host_greedy_sample` takes the argmax of the fixed
 *              graph's logits, ties going to the lower index.
 *            - stop condition: stop on `<eos>` (`stop = "eos"`) or after
 *              `max_steps` iterations (`stop = "step_limit"`), never inside
 *              the graph.
 *            - loop state: `{prompt_tokens, generated, current token, step}` is
 *              host-owned; the graph is stateless and re-run with a fresh input
 *              tensor each step.
 *            - output post-processing: `host_detokenize` turns the generated ids
 *              back into text.
 * @note [zh] **宿主编排契约。** 所有编排都归 host，并只住在这个示例层
 *            （`test_package`），绝不进入库 ABI 或图词表：
 *            - 输入预处理：`host_tokenize` 把提示词映射成 id，遇到未知词在打开任何图
 *              之前拒绝；`host_fill_input` 从 host 循环状态推导每一步的输入张量。
 *            - 采样：`host_greedy_sample` 对固定图的 logits 取 argmax，平局取较小
 *              下标。
 *            - 停止条件：遇到 `<eos>`（`stop = "eos"`）或走满 `max_steps`
 *              （`stop = "step_limit"`），绝不在图内判断。
 *            - 循环状态：`{prompt_tokens, generated, 当前 token, step}` 归 host；
 *              图是无状态的，每一步都用新的输入张量重跑。
 *            - 输出后处理：`host_detokenize` 把生成的 id 变回文本。
 * @note [en] There is no `tokenizer`, `sampler` or `host_loop` graph operator:
 *            `HostLoopMin.HostBoundaryAndAbiStayOutOfTheGraph` checks that the
 *            public op descriptors have no such names, and
 *            `structure_extension_gate.py` scans the public surface for
 *            F-layer structural symbols. This file is an example/contract, not
 *            a published tokenizer or sampler product.
 * @note [zh] 图里没有 `tokenizer`、`sampler` 或 `host_loop` 算子：
 *            `HostLoopMin.HostBoundaryAndAbiStayOutOfTheGraph` 检查公开算子描述符
 *            里没有这些名字，`structure_extension_gate.py` 还会扫描公开面里的 F 层
 *            结构符号。本文件是示例/契约，不构成对外发布的 tokenizer/sampler 产品。
 * @since 0.1.0
 */

namespace {

constexpr std::uint32_t kDefaultMaxSteps = 3U;
constexpr std::int32_t kDefaultEos = 3;

const std::map<std::string, std::int32_t>& host_vocabulary() {
    static const std::map<std::string, std::int32_t> vocabulary = {
        {"loop", 0},
        {"world", 1},
        {"hello", 2},
        {"<eos>", 3},
    };
    return vocabulary;
}

const std::map<std::int32_t, std::string>& host_inverse_vocabulary() {
    static const std::map<std::int32_t, std::string> inverse = [] {
        std::map<std::int32_t, std::string> table;
        for (const auto& entry : host_vocabulary()) {
            table[entry.second] = entry.first;
        }
        return table;
    }();
    return inverse;
}

/* Input preprocessing (host): split the prompt into known words; an unknown
 * word is refused here, before the graph is touched.
 *
 * 输入预处理（host）：把提示按已知词切分；未知词在这里就被拒绝，此时还没有碰图。 */
bool host_tokenize(const std::string& text, std::vector<std::int32_t>* ids, std::string* error) {
    ids->clear();
    std::stringstream stream(text);
    std::string word;
    while (stream >> word) {
        const auto found = host_vocabulary().find(word);
        if (found == host_vocabulary().end()) {
            *error = "host tokenizer refused unknown word '" + word + "'";
            ids->clear();
            return false;
        }
        ids->push_back(found->second);
    }
    if (ids->empty()) {
        *error = "host tokenizer refused an empty prompt";
        return false;
    }
    return true;
}

/* Output post-processing (host): ids back to words, unknown ids spelled
 * `<tN>` so the contract never hides a token.
 *
 * 输出后处理（host）：id 变回词；未知 id 写成 `<tN>`，契约不会隐藏任何 token。 */
std::string host_detokenize(const std::vector<std::int32_t>& ids) {
    const auto& inverse = host_inverse_vocabulary();
    std::string text;
    for (std::size_t i = 0U; i < ids.size(); ++i) {
        if (i != 0U) {
            text += ' ';
        }
        const auto found = inverse.find(ids[i]);
        text += found == inverse.end() ? ("<t" + std::to_string(ids[i]) + ">") : found->second;
    }
    return text;
}

/* Sampling (host): greedy argmax over the logits the graph wrote; equal
 * logits keep the lower index so the answer does not depend on scan order.
 *
 * 采样（host）：对图写出的 logits 做贪心 argmax；相等时保留较小下标，答案不依赖
 * 扫描顺序。 */
std::int32_t host_greedy_sample(const float* logits, std::uint32_t vocab) {
    if ((logits == nullptr) || (vocab == 0U)) {
        return -1;
    }
    std::uint32_t best = 0U;
    for (std::uint32_t i = 1U; i < vocab; ++i) {
        if (logits[i] > logits[best]) {
            best = i;
        }
    }
    return static_cast<std::int32_t>(best);
}

/* Per-step input preprocessing (host): fill the fixed graph's input tensor from
 * the host loop state (current token and step index). Small integers only, so
 * the tensor is exact and reproducible on every host.
 *
 * 每步输入预处理（host）：从 host 循环状态（当前 token 与步号）填固定图的输入
 * 张量。只用小整数，张量在任何宿主上都精确且可复现。 */
void host_fill_input(float* input, std::uint32_t extent, std::int32_t token, std::uint32_t step) {
    for (std::uint32_t i = 0U; i < extent; ++i) {
        const std::uint32_t value =
            ((i * 2U) + static_cast<std::uint32_t>(token) + (step * 3U) + 2U) % 5U;
        input[i] = static_cast<float>(value) - 2.0F;
    }
}

struct HostLoopConfig {
    std::uint32_t max_steps = kDefaultMaxSteps;
    std::int32_t eos = kDefaultEos;
};

struct HostLoopResult {
    bool ok = false;
    std::string error;
    std::vector<std::int32_t> prompt_tokens;
    std::vector<std::int32_t> generated;
    std::uint32_t steps = 0U;
    std::string stop = "none";
    std::string text;
};

struct FixedGraph {
    infr_blob_graph blob{};
    infr_blob_plan plan{};
    std::vector<infr_graph_slot> slots;
    std::vector<infr_graph_node> nodes;
    std::vector<std::uint32_t> edges;
    std::vector<std::uint64_t> params;
    std::vector<std::uint8_t> workspace_storage;
    std::vector<std::uint8_t> state_storage;
    infr_workspace workspace{};
    infr_state_region state{};
    infr_graph graph{};
    std::uint32_t input_slot = 0U;
    std::uint32_t output_slot = 0U;

    bool load(const std::vector<std::uint8_t>& bytes, std::string* error) {
        if ((bytes.empty()) ||
            (infr_blob_graph_open(bytes.data(), static_cast<std::uint32_t>(bytes.size()), &blob) !=
             INFR_OK) ||
            (infr_blob_graph_plan(&blob, &plan) != INFR_OK)) {
            *error = "host loop: the fixed static graph was refused at open/plan";
            return false;
        }
        if ((infr_blob_graph_slot_index(&blob, "ma", &input_slot) != INFR_OK) ||
            (infr_blob_graph_slot_index(&blob, "my", &output_slot) != INFR_OK)) {
            *error = "host loop: the fixed static graph has no ma/my slot";
            return false;
        }
        slots.assign(plan.slot_count, infr_graph_slot{});
        nodes.assign(plan.node_count, infr_graph_node{});
        edges.assign(plan.edge_count, 0U);
        if (plan.param_bytes != 0U) {
            params.assign((plan.param_bytes + 7U) / 8U, 0U);
        }
        if (infr_blob_graph_build(&blob, slots.data(), plan.slot_count, nodes.data(), plan.node_count,
                                  edges.data(), plan.edge_count,
                                  plan.param_bytes != 0U ? params.data() : nullptr,
                                  plan.param_bytes) != INFR_OK) {
            *error = "host loop: the fixed static graph was refused at build";
            return false;
        }
        /* The host owns the legs and the forward scratch headroom; the graph
         * itself never allocates. 宿主持有存储腿与前向 scratch 余量；图本身不分配。 */
        workspace_storage.assign(static_cast<std::size_t>(plan.workspace_bytes) + 65536U, 0U);
        state_storage.assign(plan.state_bytes, 0U);
        if ((infr_workspace_init(&workspace, workspace_storage.data(), workspace_storage.size()) !=
             INFR_OK) ||
            (infr_state_init(&state, state_storage.data(), state_storage.size()) != INFR_OK) ||
            (infr_graph_init(&graph, INFR_GRAPH_EVAL, slots.data(), plan.slot_count, nodes.data(),
                             plan.node_count, &workspace, nullptr, &state) != INFR_OK)) {
            *error = "host loop: the fixed static graph failed to initialise";
            return false;
        }
        if ((infr_blob_graph_constants(&blob, &graph) < 0) || (infr_state_seal(&state) != INFR_OK)) {
            *error = "host loop: the fixed static graph constants were not copied";
            return false;
        }
        return true;
    }
};

/* The 3-step host decode loop. The only state carried between steps is the
 * host's `HostLoopResult`; the fixed graph is re-run from the input tensor the
 * host rewrites each step.
 *
 * 3 步宿主 decode 循环。步间唯一的状态是 host 的 `HostLoopResult`；固定图每一步
 * 都用 host 重写的输入张量重新运行。 */
HostLoopResult run_host_loop(const std::vector<std::uint8_t>& model_bytes, const std::string& prompt,
                             const HostLoopConfig& config) {
    HostLoopResult result;
    /* Input preprocessing runs before any graph is opened: a refused prompt
     * never touches the model. 输入预处理先于打开任何图：被拒的提示不会碰模型。 */
    if (!host_tokenize(prompt, &result.prompt_tokens, &result.error)) {
        return result;
    }
    FixedGraph fixed;
    if (!fixed.load(model_bytes, &result.error)) {
        return result;
    }
    if (infr_kernel_init() != INFR_OK) {
        result.error = "host loop: kernel init failed";
        return result;
    }
    (void)infr_kernel_set_tier(INFR_TIER_SCALAR);

    const std::uint32_t input_extent = fixed.slots[fixed.input_slot].elem_count;
    const std::uint32_t vocab = fixed.slots[fixed.output_slot].elem_count;
    auto* input = static_cast<float*>(infr_graph_slot_data(&fixed.graph, fixed.input_slot));
    const auto* logits = static_cast<const float*>(infr_graph_slot_data(&fixed.graph, fixed.output_slot));
    if ((input == nullptr) || (logits == nullptr) || (vocab == 0U)) {
        result.error = "host loop: the fixed static graph has no readable input/out tensor";
        return result;
    }

    std::int32_t current = result.prompt_tokens.back();
    result.stop = "step_limit";
    for (std::uint32_t step = 0U; step < config.max_steps; ++step) {
        host_fill_input(input, input_extent, current, step);
        if (infr_graph_forward(&fixed.graph) != INFR_OK) {
            result.error = "host loop: the fixed static graph refused the forward";
            return result;
        }
        const std::int32_t next = host_greedy_sample(logits, vocab);
        result.generated.push_back(next);
        result.steps = step + 1U;
        if (next == config.eos) {
            result.stop = "eos";
            break;
        }
        current = next;
    }
    result.text = host_detokenize(result.generated);
    result.ok = true;
    return result;
}

struct Golden {
    std::string model;
    std::string prompt;
    std::string sampler;
    std::int32_t eos = kDefaultEos;
    std::uint32_t max_steps = kDefaultMaxSteps;
    std::vector<std::int32_t> prompt_tokens;
    std::vector<std::int32_t> generated_tokens;
    std::uint32_t steps = 0U;
    std::string stop;
    std::string output_text;
};

std::vector<std::int32_t> parse_ids(const std::string& text) {
    std::vector<std::int32_t> ids;
    std::stringstream stream(text);
    std::string item;
    while (std::getline(stream, item, ',')) {
        ids.push_back(static_cast<std::int32_t>(std::stoi(item)));
    }
    return ids;
}

Golden read_golden(const std::string& path) {
    Golden golden;
    std::ifstream stream(path);
    std::string line;
    while (std::getline(stream, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty() || line[0] == '#') {
            continue;
        }
        const std::size_t equals = line.find('=');
        if (equals == std::string::npos) {
            continue;
        }
        const std::string key = line.substr(0U, equals);
        const std::string value = line.substr(equals + 1U);
        if (key == "model") {
            golden.model = value;
        } else if (key == "prompt") {
            golden.prompt = value;
        } else if (key == "sampler") {
            golden.sampler = value;
        } else if (key == "eos") {
            golden.eos = static_cast<std::int32_t>(std::stoi(value));
        } else if (key == "max_steps") {
            golden.max_steps = static_cast<std::uint32_t>(std::stoul(value));
        } else if (key == "prompt_tokens") {
            golden.prompt_tokens = parse_ids(value);
        } else if (key == "generated_tokens") {
            golden.generated_tokens = parse_ids(value);
        } else if (key == "steps") {
            golden.steps = static_cast<std::uint32_t>(std::stoul(value));
        } else if (key == "stop") {
            golden.stop = value;
        } else if (key == "output_text") {
            golden.output_text = value;
        }
    }
    return golden;
}

std::vector<std::uint8_t> read_bytes(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    return std::vector<std::uint8_t>((std::istreambuf_iterator<char>(stream)),
                                     std::istreambuf_iterator<char>());
}

} // namespace

TEST(HostLoopMin, ThreeStepLoopIsDeterministicAndMatchesGolden) {
    const std::string root = std::string(RESOURCES_PATH);
    const Golden golden = read_golden(root + "/kat/host_loop_min.golden");
    ASSERT_FALSE(golden.model.empty());
    ASSERT_EQ("greedy-argmax", golden.sampler);
    ASSERT_EQ(kDefaultMaxSteps, golden.max_steps);

    const std::vector<std::uint8_t> model_bytes = read_bytes(root + "/" + golden.model);
    ASSERT_FALSE(model_bytes.empty()) << "missing fixed static graph " << golden.model;

    const HostLoopConfig config{};
    const HostLoopResult first = run_host_loop(model_bytes, golden.prompt, config);
    ASSERT_TRUE(first.ok) << first.error;
    EXPECT_EQ(golden.prompt_tokens, first.prompt_tokens) << "host tokenizer output";
    EXPECT_EQ(kDefaultMaxSteps, first.steps);
    EXPECT_EQ("step_limit", first.stop);
    EXPECT_EQ(golden.generated_tokens, first.generated)
        << "host greedy sampler output; stop=" << first.stop << " text=" << first.text;
    EXPECT_EQ(golden.steps, first.steps);
    EXPECT_EQ(golden.stop, first.stop);
    EXPECT_EQ(golden.output_text, first.text);

    /* A second fresh run produces the same tokens, steps, stop reason and text:
     * the loop state lives only in the host and nothing survives a run. */
    const HostLoopResult second = run_host_loop(model_bytes, golden.prompt, config);
    ASSERT_TRUE(second.ok) << second.error;
    EXPECT_EQ(first.prompt_tokens, second.prompt_tokens);
    EXPECT_EQ(first.generated, second.generated);
    EXPECT_EQ(first.steps, second.steps);
    EXPECT_EQ(first.stop, second.stop);
    EXPECT_EQ(first.text, second.text);
}

TEST(HostLoopMin, HostBoundaryAndAbiStayOutOfTheGraph) {
    const std::string root = std::string(RESOURCES_PATH);
    const Golden golden = read_golden(root + "/kat/host_loop_min.golden");
    ASSERT_FALSE(golden.model.empty());
    ASSERT_FALSE(golden.generated_tokens.empty());
    const std::vector<std::uint8_t> model_bytes = read_bytes(root + "/" + golden.model);
    ASSERT_FALSE(model_bytes.empty());

    /* Preprocessing is refused before the graph is opened: an unknown word with
     * no model bytes still reports the tokenizer's refusal. */
    const HostLoopResult refused = run_host_loop(std::vector<std::uint8_t>{}, "hello unknown", HostLoopConfig{});
    EXPECT_FALSE(refused.ok);
    EXPECT_NE(std::string::npos, refused.error.find("host tokenizer")) << refused.error;
    EXPECT_TRUE(refused.generated.empty());
    EXPECT_EQ(0U, refused.steps);

    /* Sampling: ties go to the lower index, and an empty vocabulary is refused. */
    const float tie_logits[4] = {1.0F, 3.0F, 3.0F, 0.5F};
    EXPECT_EQ(1, host_greedy_sample(tie_logits, 4U));
    EXPECT_EQ(-1, host_greedy_sample(tie_logits, 0U));
    EXPECT_EQ(-1, host_greedy_sample(nullptr, 4U));

    /* Stop condition: an eos equal to the first sampled token stops after one
     * step instead of running the full three. */
    HostLoopConfig stop_on_eos{};
    stop_on_eos.eos = golden.generated_tokens.front();
    const HostLoopResult one_step = run_host_loop(model_bytes, golden.prompt, stop_on_eos);
    ASSERT_TRUE(one_step.ok) << one_step.error;
    EXPECT_EQ(1U, one_step.steps);
    EXPECT_EQ("eos", one_step.stop);
    ASSERT_EQ(1U, one_step.generated.size());
    EXPECT_EQ(golden.generated_tokens.front(), one_step.generated.front());

    /* Stop condition: a zero step budget runs no forward at all. */
    HostLoopConfig zero_steps{};
    zero_steps.max_steps = 0U;
    const HostLoopResult empty = run_host_loop(model_bytes, golden.prompt, zero_steps);
    ASSERT_TRUE(empty.ok) << empty.error;
    EXPECT_EQ(0U, empty.steps);
    EXPECT_EQ("step_limit", empty.stop);
    EXPECT_TRUE(empty.generated.empty());

    /* ABI leak check: F-layer orchestration names are not graph operators. */
    EXPECT_EQ(nullptr, infr_op_get_info_by_name("tokenizer"));
    EXPECT_EQ(nullptr, infr_op_get_info_by_name("sampler"));
    EXPECT_EQ(nullptr, infr_op_get_info_by_name("host_loop"));
}
