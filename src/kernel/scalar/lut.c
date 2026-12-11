// Conan::ImportStart
#include <stdint.h>

#include "scalar_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_scalar
 * @file
 * @brief [en] Int8 lookup table: the reference for the `lut` cell.
 * @brief [zh] int8 查表：`lut` 格的参考实现。
 * @since 0.1.0
 */

/**
 * @brief [en] y[i] = table[(uint8_t)x[i]] over `element_count` int8 elements.
 * @brief [zh] 对 `element_count` 个 int8 元素计算 y[i] = table[(uint8_t)x[i]]。
 * @note [en] The index is read as **unsigned**: the domain of an int8 activation is all 256 values,
 *            and `-128` has to reach entry 128, not entry -128 (which does not exist). Reading it as
 *            `int8_t` and adding 128 would give the same answer only for tables generated that way,
 *            so the table's own convention is `uint8` and the generator that writes it says the same
 *            thing -- a script and a kernel that disagree here produce a model that runs and is
 *            wrong in the quiet half of the range.
 * @note [zh] 下标按**无符号**读：int8 激活的定义域是全部 256 个值，而 `-128` 必须到第 128 项，不是
 *            第 -128 项（它不存在）。加成 128 的写法只有在表也是那么生成的时候才给出同样的答案，
 *            所以表的约定就是 `uint8`，写表的生成器说的是同一件事——脚本与内核在这里不一致，得到的
 *            是一个能跑、并且在安静的那一半区间上全错的模型。
 * @note [en] `quant` is unused by design: the table already contains quantised output bytes, so
 *            there is no `(scale, zero_point)` arithmetic to do. Requantising here would apply the
 *            calibration twice -- once inside the table, once on the way out.
 * @note [zh] `quant` 按设计不用：表里装的已经是量化后的输出字节，没有 `(scale, 零点)` 可算。在这里
 *            再量化一次，等于把标定用两遍——表里一遍、出口一遍。
 * @since 0.1.0
 */
infr_status infr_scalar_lut_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                               const infr_quant *quant) {
    const int8_t *x;
    const uint8_t *table;
    int8_t *y;
    uint32_t i;

    (void)quant; /* The table holds the quantised answer; see the note above. */
    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || inputs[1] == NULL || outputs[0] == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    x = (const int8_t *)inputs[0];
    table = (const uint8_t *)inputs[1];
    y = (int8_t *)outputs[0];
    for (i = 0U; i < element_count; ++i) {
        /* The cast is the unsigned read the documentation promises; `int8_t`
         * promotes to int and a plain `table[x[i]]` would index backwards for
         * every negative value.
         *
         * 这个强制转换就是文档承诺的无符号读；`int8_t` 会提升成 int，直接 `table[x[i]]`
         * 会让每一个负值都反向索引。 */
        const uint8_t index = (uint8_t)x[i];
        y[i] = (int8_t)table[index];
    }
    return INFR_OK;
}
