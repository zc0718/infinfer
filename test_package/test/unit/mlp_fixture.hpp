// Shared 4 -> 6 -> 6 -> 2 scalar MLP graph used by the gradient and adaptation
// tests.
#pragma once

#include <cstdint>

#include <infinfer/infinfer.h>

namespace mlp_fixture {

enum : uint32_t {
    S_X = 0,
    S_W1 = 1,
    S_Z1 = 2,
    S_A1 = 3,
    S_W2 = 4,
    S_Z2 = 5,
    S_A2 = 6,
    S_W3 = 7,
    S_Y = 8,
    S_T = 9,
    S_NEGT = 10,
    S_M1 = 11,
    S_DIFF = 12,
    S_SQ = 13,
    S_LOSS = 14,
    S_COUNT = 15,
};

inline const infr_graph_slot kSlots[S_COUNT] = {
    {.elem_count = 4, .rows = 1, .cols = 4, .is_parameter = 0},
    {.elem_count = 24, .rows = 6, .cols = 4, .is_parameter = 1},
    {.elem_count = 6, .rows = 1, .cols = 6, .is_parameter = 0},
    {.elem_count = 6, .rows = 1, .cols = 6, .is_parameter = 0},
    {.elem_count = 36, .rows = 6, .cols = 6, .is_parameter = 1},
    {.elem_count = 6, .rows = 1, .cols = 6, .is_parameter = 0},
    {.elem_count = 6, .rows = 1, .cols = 6, .is_parameter = 0},
    {.elem_count = 12, .rows = 2, .cols = 6, .is_parameter = 1},
    {.elem_count = 2, .rows = 1, .cols = 2, .is_parameter = 0},
    {.elem_count = 2, .rows = 1, .cols = 2, .is_parameter = 0},
    {.elem_count = 2, .rows = 1, .cols = 2, .is_parameter = 0},
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},
    {.elem_count = 2, .rows = 1, .cols = 2, .is_parameter = 0},
    {.elem_count = 2, .rows = 1, .cols = 2, .is_parameter = 0},
    {.elem_count = 1, .rows = 1, .cols = 1, .is_parameter = 0},
};

inline const uint32_t kFc1In[2] = {S_X, S_W1};
inline const uint32_t kZ1Out[1] = {S_Z1};
inline const uint32_t kRelu1In[1] = {S_Z1};
inline const uint32_t kA1Out[1] = {S_A1};
inline const uint32_t kFc2In[2] = {S_A1, S_W2};
inline const uint32_t kZ2Out[1] = {S_Z2};
inline const uint32_t kRelu2In[1] = {S_Z2};
inline const uint32_t kA2Out[1] = {S_A2};
inline const uint32_t kFc3In[2] = {S_A2, S_W3};
inline const uint32_t kYOut[1] = {S_Y};
inline const uint32_t kScaleIn[2] = {S_T, S_M1};
inline const uint32_t kNegtOut[1] = {S_NEGT};
inline const uint32_t kAddIn[2] = {S_Y, S_NEGT};
inline const uint32_t kDiffOut[1] = {S_DIFF};
inline const uint32_t kSquareIn[2] = {S_DIFF, S_DIFF};
inline const uint32_t kSqOut[1] = {S_SQ};
inline const uint32_t kSumIn[1] = {S_SQ};
inline const uint32_t kLossOut[1] = {S_LOSS};

inline const infr_graph_node kNodes[9] = {
    {.op = "fc", .inputs = kFc1In, .input_count = 2, .outputs = kZ1Out, .output_count = 1},
    {.op = "relu", .inputs = kRelu1In, .input_count = 1, .outputs = kA1Out, .output_count = 1},
    {.op = "fc", .inputs = kFc2In, .input_count = 2, .outputs = kZ2Out, .output_count = 1},
    {.op = "relu", .inputs = kRelu2In, .input_count = 1, .outputs = kA2Out, .output_count = 1},
    {.op = "fc", .inputs = kFc3In, .input_count = 2, .outputs = kYOut, .output_count = 1},
    {.op = "scale", .inputs = kScaleIn, .input_count = 2, .outputs = kNegtOut, .output_count = 1},
    {.op = "add", .inputs = kAddIn, .input_count = 2, .outputs = kDiffOut, .output_count = 1},
    {.op = "mul", .inputs = kSquareIn, .input_count = 2, .outputs = kSqOut, .output_count = 1},
    {.op = "sum", .inputs = kSumIn, .input_count = 1, .outputs = kLossOut, .output_count = 1},
};

} // namespace mlp_fixture
