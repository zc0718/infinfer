// Conan::ImportStart
#pragma once
// Conan::ImportEnd

/*!
 * @brief [en] `kvdecode` chain: a prompt pass and three decode steps over a key/value cache, on the
 *            target.
 * @brief [zh] `kvdecode` 链：一次整段与三步解码走过一份键/值缓存，在目标端跑通。
 * @note [en] The graph is one `attention` node and three `attention_cache` nodes, gathered into a
 *            single leaf by `concat`. The three caches live in **persistent** slots, which is the part
 *            that only the target can prove: the executor does not ask the caller for them, does not
 *            copy over them, and -- after the fix this fixture forced -- does not hand their memory to a
 *            later dead buffer.
 * @note [zh] 图是一个 `attention` 节点加三个 `attention_cache` 节点，由 `concat` 收拢成一个叶子。三份
 *            缓存住在**持久**槽里，而这正是只有目标端能证明的部分：执行器不向调用方索要它们、不覆盖它们，
 *            而且——在这份夹具迫使的修复之后——不把她们的内存交给后面某个死缓冲区。
 * @note [en] Two comparisons, and neither is a formality. The twelve numbers are checked against the
 *            generator's `double` reference with `1e-5`, because `expf` is a libm call and newlib and
 *            glibc round it differently in the last place; and the third decode step is compared with
 *            the prompt's third row **byte for byte**, because both come from this library's own
 *            arithmetic, where "a decode step is a full pass that stops early" has to hold exactly.
 * @note [zh] 两条比较，都不是形式。十二个数字对着生成器的 `double` 参考按 `1e-5` 比，因为 `expf` 是
 *            libm 调用、newlib 与 glibc 在最后一位上舍入不同；而第三步解码与整段的第三行按**逐字节**
 *            比，因为两者都出自本库自己的算术——在那里"解码一步就是提前停下的整段"必须精确成立。
 * @since 0.1.0
 */

/** @brief [en] What the chain produces: six rows of two numbers, prompt first. */
/** @brief [zh] 链产出的东西：六行、每行两个数，整段在前。 */
typedef struct kat_kvdecode_result {
    /**
     * @brief [en] Prompt rows 0..2 then decode steps 0..2, two numbers each.
     * @brief [zh] 整段第 0..2 行，然后是解码第 0..2 步，各两个数。
     */
    float out[12];
    /**
     * @brief [en] Number of numbers compared; the driver refuses a zero here, because "nothing
     *            compared" would otherwise read as a pass.
     * @brief [zh] 比较过的数字个数；驱动拒绝零，否则"什么都没比"会被读成通过。
     */
    unsigned compared;
    /**
     * @brief [en] Number of numbers the graph produced.
     * @brief [zh] 图产出的数字个数。
     */
    unsigned elements;
    /**
     * @brief [en] Index of the first disagreeing number, or `~0u` when every one agreed.
     * @brief [zh] 第一个不一致数字的下标，全部一致时是 `~0u`。
     */
    unsigned mismatched;
    /**
     * @brief [en] Always zero here: this chain has no matrix-versus-registry question to answer.
     * @brief [zh] 这里恒为零：本链没有"矩阵与注册表"之争要回答。
     */
    unsigned missing;
} kat_kvdecode_result;

/**
 * @brief [en] Run the graph and return the chain's verdict.
 * @brief [zh] 跑图并返回链的判定。
 * @param result [en] Receives the twelve numbers; also receives them when the verdict is a mismatch.
 * @param result [zh] 收到十二个数字；判定为不一致时也照样收到。
 * @return `KAT_BLOB_OK`, or the first thing that went wrong.
 * @since 0.1.0
 */
int kat_kvdecode_run(kat_kvdecode_result *result);

/**
 * @brief [en] How many bytes `kat_kvdecode_expect` writes.
 * @brief [zh] `kat_kvdecode_expect` 写多少字节。
 * @since 0.1.0
 */
unsigned kat_kvdecode_expect_len(void);

/**
 * @brief [en] Copy the result into the driver's buffer.
 * @brief [zh] 把结果拷进驱动的缓冲区。
 * @since 0.1.0
 */
void kat_kvdecode_expect(const kat_kvdecode_result *result, unsigned char *out);
