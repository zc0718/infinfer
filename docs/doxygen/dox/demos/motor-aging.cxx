// motor-aging.cxx -- one self-supervised update of a 14-slot, 8-node
// inverse-dynamics head in INFR_GRAPH_STEP mode. The application supplies the
// measured feature vector and the applied voltage; the graph computes forward,
// backward and one SGD step without a teacher oracle.
//
// Build (host): c++ -std=c++17 -I include motor-aging.cxx -linfinfer_cpp -linfinfer
#include <infinfer/infinfer.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

enum {
    AG_X = 0,
    AG_W1 = 1,
    AG_Z1 = 2,
    AG_H = 3,
    AG_W2 = 4,
    AG_Y0 = 5,
    AG_B2 = 6,
    AG_Y = 7,
    AG_T = 8,
    AG_NEGT = 9,
    AG_M1 = 10,
    AG_DIFF = 11,
    AG_SQ = 12,
    AG_LOSS = 13,
    AG_SLOTS = 14
};

const infr_graph_slot kSlots[AG_SLOTS] = {
    {4, 1, 4, 0, INFR_DTYPE_F32},  {24, 6, 4, 1, INFR_DTYPE_F32}, {6, 1, 6, 0, INFR_DTYPE_F32},
    {6, 1, 6, 0, INFR_DTYPE_F32},  {6, 1, 6, 1, INFR_DTYPE_F32},  {1, 1, 1, 0, INFR_DTYPE_F32},
    {1, 1, 1, 1, INFR_DTYPE_F32},  {1, 1, 1, 0, INFR_DTYPE_F32},  {1, 1, 1, 0, INFR_DTYPE_F32},
    {1, 1, 1, 0, INFR_DTYPE_F32},  {1, 1, 1, 0, INFR_DTYPE_F32},  {1, 1, 1, 0, INFR_DTYPE_F32},
    {1, 1, 1, 0, INFR_DTYPE_F32},  {1, 1, 1, 0, INFR_DTYPE_F32},
};

const uint32_t kFc1In[2] = {AG_X, AG_W1};
const uint32_t kZ1Out[1] = {AG_Z1};
const uint32_t kTanhIn[1] = {AG_Z1};
const uint32_t kHOut[1] = {AG_H};
const uint32_t kFc2In[2] = {AG_H, AG_W2};
const uint32_t kY0Out[1] = {AG_Y0};
const uint32_t kBiasIn[2] = {AG_Y0, AG_B2};
const uint32_t kYOut[1] = {AG_Y};
const uint32_t kNegTIn[2] = {AG_T, AG_M1};
const uint32_t kNegTOut[1] = {AG_NEGT};
const uint32_t kDiffIn[2] = {AG_Y, AG_NEGT};
const uint32_t kDiffOut[1] = {AG_DIFF};
const uint32_t kSqIn[2] = {AG_DIFF, AG_DIFF};
const uint32_t kSqOut[1] = {AG_SQ};
const uint32_t kSumIn[1] = {AG_SQ};
const uint32_t kSumOut[1] = {AG_LOSS};

const infr_graph_node kNodes[8] = {
    {"fc", kFc1In, 2, kZ1Out, 1, nullptr},      {"tanh", kTanhIn, 1, kHOut, 1, nullptr},
    {"fc", kFc2In, 2, kY0Out, 1, nullptr},      {"add", kBiasIn, 2, kYOut, 1, nullptr},
    {"scale", kNegTIn, 2, kNegTOut, 1, nullptr}, {"add", kDiffIn, 2, kDiffOut, 1, nullptr},
    {"mul", kSqIn, 2, kSqOut, 1, nullptr},      {"sum", kSumIn, 1, kSumOut, 1, nullptr},
};

int fail(const char* what, int status) {
    std::fprintf(stderr, "%s failed: %d\n", what, status);
    return 1;
}

void features(float x[4], float omega, float accel) {
    x[0] = accel / 100.0f;
    x[1] = omega / 200.0f;
    x[2] = std::tanh(omega / 20.0f);
    x[3] = 1.0f;
}

} // namespace

int main() {
    double state_mem[36] = {};
    double activation_mem[128] = {};
    infr_state_region state{};
    infr_activation_region activation{};
    infr_graph graph{};

    int status = infr_kernel_init();
    if (status != INFR_OK) {
        return fail("infr_kernel_init", status);
    }
    status = infr_kernel_set_tier(INFR_TIER_SCALAR);
    if (status != INFR_OK) {
        return fail("infr_kernel_set_tier", status);
    }
    status = infr_state_init(&state, state_mem, sizeof state_mem);
    if (status != INFR_OK) {
        return fail("infr_state_init", status);
    }
    status = infr_activation_init(&activation, activation_mem, sizeof activation_mem);
    if (status != INFR_OK) {
        return fail("infr_activation_init", status);
    }
    status = infr_graph_init(&graph, INFR_GRAPH_STEP, kSlots, AG_SLOTS, kNodes, 8, nullptr, &activation, &state);
    if (status != INFR_OK) {
        return fail("infr_graph_init", status);
    }
    const uint32_t trainable[3] = {AG_W1, AG_W2, AG_B2};
    status = infr_graph_set_trainable(&graph, trainable, 3U);
    if (status != INFR_OK) {
        return fail("infr_graph_set_trainable", status);
    }
    *static_cast<float*>(infr_graph_slot_data(&graph, AG_M1)) = -1.0f;
    status = infr_state_seal(&state);
    if (status != INFR_OK) {
        return fail("infr_state_seal", status);
    }

    float input[4];
    features(input, 100.0f, 20.0f);
    std::memcpy(infr_graph_slot_data(&graph, AG_X), input, sizeof input);
    *static_cast<float*>(infr_graph_slot_data(&graph, AG_T)) = 7.2f;

    status = infr_graph_forward(&graph);
    if (status != INFR_OK) {
        return fail("infr_graph_forward", status);
    }
    *static_cast<float*>(infr_graph_grad_data(&graph, AG_LOSS)) = 1.0f;
    status = infr_graph_backward(&graph);
    if (status != INFR_OK) {
        return fail("infr_graph_backward", status);
    }
    status = infr_graph_step(&graph, 1.0e-4f);
    if (status != INFR_OK) {
        return fail("infr_graph_step", status);
    }
    std::printf("motor aging tick: %d slots, 8 nodes, forward/backward/step OK\n", AG_SLOTS);
    return 0;
}
