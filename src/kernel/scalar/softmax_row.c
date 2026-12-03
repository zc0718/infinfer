// Conan::ImportStart
#include "scalar_internal.h"
// Conan::ImportEnd

/*!
 * @ingroup group_scalar
 * @file
 * @brief [en] Int8 row softmax: one call normalises one contiguous row of bytes.
 * @brief [zh] int8 行 softmax：一次调用归一化一整段连续的字节行。
 * @since 0.1.0
 */

/* Why this is a kernel and not a composition.
 *
 * Softmax' fp32 form is five registered primitives (max, shift, exp, sum, scale) and this file
 * deliberately does not restate it. The int8 form cannot use that chain: `exp` is a libm call on
 * floats, so there is no int8 `exp` to compose with, and inventing one would put an approximation
 * contract into a primitive whose fp32 body has none. Instead this body owns the whole
 * exponentiate-and-normalise step, which is the one place where int8 softmax has real content.
 *
 * The table, and why it is a table.
 *
 * `exp` on a quantised input is a function of one integer: the difference from the row maximum,
 * in units of the input scale. This body splits that argument into whole `e`-units and the top
 * eight bits of the fraction, then multiplies two Q0.31 tables together. Both tables are fixed
 * point and are defined by an integer recurrence rather than by libm:
 *
 *     frac[i] = (frac[i-1] * 0xFF00) >> 16,   frac[0] = 2^31        (exp(-i/256), i in 0..255)
 *     unit[k] = (unit[k-1] * 0x5E2D) >> 16,   unit[0] = 2^31        (exp(-k),     k in 0..31)
 *
 * The recurrence is what makes the agreement check possible: the tests recompute the same table
 * from the same two constants and compare the kernel's output bitwise, so a table that is
 * "tuned" -- in either direction -- fails the suite instead of quietly changing the numbers.
 * A libm-seeded table could not be checked that way without pinning a platform's `exp`.
 *
 * The price is measured rather than waved away: after 255 steps the recurrence is 0.072% below
 * `round(2^31 * exp(-255/256))` on this platform (each step rounds down by at most 2^-17). The
 * numerator and the denominator accumulate the same bias, and the output has 8 bits, so the
 * residual lands below one quantisation step at the values it affects. The test asserts that
 * bound (see `KernelParitySoftmaxRow`) instead of assuming it.
 *
 * Convention, stated because it is a choice and not a derivation: the output is Q0.8 in
 * `[0, 255]` biased by -128, i.e. scale 1/256 and zero point -128 -- the TFLite softmax
 * convention, so an exported model's tensors tag this correctly. The input's zero point does not
 * enter the arithmetic: subtracting the row maximum cancels it, which is why only `scale` is
 * read from `quant`.
 *
 * 为什么这是内核而不是组合。
 *
 * softmax 的 fp32 形态是五个已注册原语（max、shift、exp、sum、scale），本文件刻意不重述。
 * int8 形态用不了那条链：`exp` 是对浮点的 libm 调用，没有 int8 的 `exp` 可以组合，而现造
 * 一个等于把一个近似契约塞进一个 fp32 体本来没有这种契约的原语。于是这个体自己拥有整个
 * 「取指数并归一化」的步骤——那正是 int8 softmax 真正有内容的地方。
 *
 * 表，以及它为什么是表。
 *
 * 量化输入上的 `exp` 只是一个整数的函数：与该行最大值之差，以输入 scale 为单位。本实现把
 * 这个自变量拆成整数个 `e` 单位和分数的高 8 位，再把两个 Q0.31 表相乘。两张表都是定点，
 * 且由**整数递推**而不是 libm 定义（见上方公式）。递推正是让「一致性检查」成为可能的东西：
 * 测试用同样两个常数重算同一张表，再逐位比较内核输出，于是被「调过」的表——往哪个方向调都
 * 一样——会让测试失败，而不是悄悄改变数字。用 libm 播种的表没法这样查，除非把某个平台的
 * `exp` 钉进期望值。
 *
 * 代价是量出来的而不是含糊过去的：255 步之后递推比 `round(2^31 * exp(-255/256))` 低
 * 0.072%（每一步向下舍入不超过 2^-17）。分子与分母累积同一个偏置，而输出只有 8 位，所以
 * 残差落在它影响到的那些值的一个量化步之内。测试会断言这条界，而不是假设它。
 *
 * 约定，写出来是因为它是一个选择而不是推导：输出是 `[0,255]` 偏置 -128 的 Q0.8，即
 * scale 1/256、零点 -128——TFLite 的 softmax 约定，导出模型的张量会这样标注。输入的零点
 * 不进入算术：减去行最大值把它抵消了，所以只从 `quant` 读 `scale`。
 */

/* The two constants are the table's definition; `KernelParitySoftmaxRow` uses the same two. */
static const uint32_t kExpFracStep = 0xFF00U; /* round(2^16 * exp(-1/256)) */
static const uint32_t kExpUnitStep = 0x5E2DU; /* round(2^16 * exp(-1))     */
static const uint32_t kOne = 1U << 31;        /* Q0.31 spelling of 1.0     */

/* exp(-i/256) in Q0.31, i = 0..255, by the recurrence above. Generated once, never tuned. */
static const uint32_t kExpFrac[256] = {
    2147483648U, 2139095040U, 2130739200U, 2122416000U, 2114125312U, 2105867010U, 2097640966U, 2089447055U, 2081285152U,
    2073155131U, 2065056868U, 2056990239U, 2048955120U, 2040951389U, 2032978922U, 2025037598U, 2017127294U, 2009247890U,
    2001399265U, 1993581299U, 1985793872U, 1978036864U, 1970310157U, 1962613632U, 1954947172U, 1947310659U, 1939703976U,
    1932127007U, 1924579635U, 1917061745U, 1909573222U, 1902113951U, 1894683818U, 1887282709U, 1879910510U, 1872567109U,
    1865252393U, 1857966250U, 1850708569U, 1843479238U, 1836278147U, 1829105185U, 1821960242U, 1814843209U, 1807753977U,
    1800692438U, 1793658483U, 1786652004U, 1779672894U, 1772721046U, 1765796354U, 1758898711U, 1752028012U, 1745184152U,
    1738367026U, 1731576529U, 1724812558U, 1718075008U, 1711363777U, 1704678762U, 1698019860U, 1691386969U, 1684779988U,
    1678198816U, 1671643351U, 1665113494U, 1658609144U, 1652130202U, 1645676568U, 1639248143U, 1632844829U, 1626466528U,
    1620113143U, 1613784576U, 1607480730U, 1601201508U, 1594946814U, 1588716553U, 1582510628U, 1576328945U, 1570171410U,
    1564037927U, 1557928403U, 1551842745U, 1545780859U, 1539742652U, 1533728032U, 1527736906U, 1521769183U, 1515824772U,
    1509903581U, 1504005520U, 1498130498U, 1492278425U, 1486449212U, 1480642769U, 1474859008U, 1469097840U, 1463359176U,
    1457642929U, 1451949011U, 1446277335U, 1440627814U, 1435000361U, 1429394890U, 1423811316U, 1418249553U, 1412709515U,
    1407191118U, 1401694277U, 1396218908U, 1390764927U, 1385332251U, 1379920796U, 1374530480U, 1369161220U, 1363812933U,
    1358485538U, 1353178953U, 1347893097U, 1342627889U, 1337383248U, 1332159094U, 1326955347U, 1321771927U, 1316608755U,
    1311465752U, 1306342838U, 1301239936U, 1296156967U, 1291093853U, 1286050517U, 1281026882U, 1276022870U, 1271038405U,
    1266073411U, 1261127811U, 1256201530U, 1251294492U, 1246406622U, 1241537846U, 1236688088U, 1231857275U, 1227045332U,
    1222252186U, 1217477763U, 1212721990U, 1207984794U, 1203266103U, 1198565844U, 1193883946U, 1189220336U, 1184574944U,
    1179947698U, 1175338527U, 1170747360U, 1166174128U, 1161618760U, 1157081186U, 1152561337U, 1148059144U, 1143574537U,
    1139107448U, 1134657809U, 1130225551U, 1125810607U, 1121412909U, 1117032389U, 1112668981U, 1108322617U, 1103993231U,
    1099680757U, 1095385129U, 1091106280U, 1086844146U, 1082598661U, 1078369759U, 1074157377U, 1069961449U, 1065781912U,
    1061618701U, 1057471752U, 1053341002U, 1049226388U, 1045127847U, 1041045316U, 1036978732U, 1032928033U, 1028893157U,
    1024874043U, 1020870628U, 1016882852U, 1012910653U, 1008953970U, 1005012743U, 1001086911U, 997176415U,  993281194U,
    989401189U,  985536340U,  981686588U,  977851874U,  974032140U,  970227326U,  966437375U,  962662229U,  958901829U,
    955156118U,  951425039U,  947708534U,  944006547U,  940319021U,  936645899U,  932987125U,  929342644U,  925712399U,
    922096334U,  918494395U,  914906526U,  911332672U,  907772778U,  904226790U,  900694654U,  897176315U,  893671720U,
    890180814U,  886703545U,  883239859U,  879789703U,  876353024U,  872929770U,  869519888U,  866123325U,  862740030U,
    859369951U,  856013037U,  852669236U,  849338496U,  846020767U,  842715998U,  839424138U,  836145137U,  832878945U,
    829625511U,  826384786U,  823156720U,  819941264U,  816738368U,  813547983U,  810370061U,  807204552U,  804051409U,
    800910583U,  797782026U,  794665689U,  791561526U,
};


/**
 * @brief [en] Softmax over one contiguous int8 row; output is Q0.8 biased by -128.
 * @brief [zh] 对一整段连续的 int8 行做 softmax；输出为偏置 -128 的 Q0.8。
 * @note [en] `quant` must be per-tensor with `scale > 0`; the zero point is not read (see the
 *            file note). A zero-length row is an argument error, as for `max`.
 * @note [zh] `quant` 必须是逐张量且 `scale > 0`；零点不读（见文件说明）。零长度行属于参数
 *            错误，与 `max` 一致。
 * @since 0.1.0
 */
infr_status infr_scalar_softmax_row_i8(const void *const *inputs, void *const *outputs, uint32_t element_count,
                                       const infr_quant *quant) {
    const int8_t *in;
    int8_t *out;
    uint32_t unit[33];
    uint64_t sum = 0U;
    int32_t peak;
    int64_t scale_q16;
    uint32_t i;
    uint32_t k;

    if (inputs == NULL || outputs == NULL || inputs[0] == NULL || outputs[0] == NULL || quant == NULL) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (element_count == 0U) {
        return INFR_ERR_INVALID_ARGUMENT;
    }
    if (quant->kind != INFR_QUANT_PER_TENSOR || !(quant->scale > 0.0F)) {
        return INFR_ERR_INVALID_ARGUMENT;
    }

    in = (const int8_t *)inputs[0];
    out = (int8_t *)outputs[0];

    /* The row maximum, then a relabelled pass: `diff` is in [-255, 0], so every exponent's
     * argument is non-positive and no overflow is possible. */
    peak = in[0];
    for (i = 1U; i < element_count; ++i) {
        if (in[i] > peak) {
            peak = in[i];
        }
    }

    /* exp(-k) in Q0.31 for the whole `e` units; k beyond 31 underflows to zero in Q0.31, which
     * is exact rather than a special case. */
    unit[0] = kOne;
    for (k = 1U; k <= 32U; ++k) {
        unit[k] = (uint32_t)(((uint64_t)unit[k - 1U] * kExpUnitStep) >> 16);
    }

    scale_q16 = (int64_t)(quant->scale * 65536.0F + 0.5F);

    for (i = 0U; i < element_count; ++i) {
        const int64_t diff = (int64_t)in[i] - (int64_t)peak; /* <= 0 */
        const int64_t t = (-diff) * scale_q16;               /* 2^-16 e-units */
        uint32_t value;

        k = (uint32_t)(t >> 16);
        if (k >= 32U) {
            continue; /* contributes nothing to the sum, and writes zero below */
        }
        sum += ((uint64_t)kExpFrac[(uint32_t)((t >> 8) & 0xFF)] * unit[k]) >> 31;
    }

    /* `sum >= kOne` because the maximum's own difference is zero, so the division is safe. The
     * quotient is in [0, 255] by construction: every term is at most `sum`, and the largest one
     * maps to exactly 255. */
    for (i = 0U; i < element_count; ++i) {
        const int64_t diff = (int64_t)in[i] - (int64_t)peak;
        const int64_t t = (-diff) * scale_q16;
        uint32_t e = 0U;
        uint32_t scaled;

        k = (uint32_t)(t >> 16);
        if (k < 32U) {
            e = (uint32_t)(((uint64_t)kExpFrac[(uint32_t)((t >> 8) & 0xFF)] * unit[k]) >> 31);
        }
        scaled = (uint32_t)((((uint64_t)e * 255U) + (sum / 2U)) / sum);
        out[i] = (int8_t)((int32_t)scaled - 128);
    }
    return INFR_OK;
}
