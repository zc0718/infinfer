/* U8 boundary fixture for the D5 zero-point shift normalisation.
 *
 * The plan keeps INFR_DTYPE_U8 in the ABI but does not duplicate a uint8 arithmetic kernel family:
 * a uint8 boundary is normalised with `q_i8 = q_u8 - 128`, `zp_i8 = zp_u8 - 128`, which preserves
 * `real = scale * (q - zp)` exactly. These rows pin the endpoints and mixed zero points; the test
 * also sweeps all 256 inputs.
 *
 * U8 边界夹具：D5 的零点平移归一。U8 留在 ABI 里但不复制 uint8 算术内核族；边界按
 * `q_i8 = q_u8 - 128`、`zp_i8 = zp_u8 - 128` 归一，精确保留 `real = scale * (q - zp)`。
 * 这些行钉住端点与混合零点；测试另外扫过全部 256 个输入。
 */
#ifndef INFR_TEST_U8_BOUNDARY_CASE_H
#define INFR_TEST_U8_BOUNDARY_CASE_H

#include <stdint.h>

typedef struct U8ShiftCase {
    uint8_t q;
    uint8_t zero_point;
    float scale;
} U8ShiftCase;

static const U8ShiftCase kU8ShiftCases[] = {
    {0U, 0U, 0.5F},     {255U, 255U, 0.5F}, {0U, 128U, 0.1F},  {127U, 128U, 0.25F},
    {128U, 128U, 0.25F}, {255U, 0U, 0.02F}, {1U, 127U, 0.005F}, {254U, 129U, 0.01F},
};

#endif
