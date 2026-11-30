// Conan::ImportStart
#include <stdint.h>
#include <string.h>

#include <infinfer/infinfer.h>

#include "generated/kat_k7_data.h"
#include "kat_chain_k7.h"
// Conan::ImportEnd

/*!
 * @brief [en] `k7_adapt` on the target: one SGD step of a 4->6->6->2 MLP, then forty, against an
 *            independent float32 reference.
 * @brief [zh] 目标端的 `k7_adapt`：4→6→6→2 的 MLP 走一步 SGD，再走四十步，对齐一份独立的
 *            float32 参考。
 * @note [en] The graph is built from the same node table the host test uses, and every number
 *            arrives from `test_package/resources/kat/k7_adapt` through the generated header, so
 *            the artifact this image runs is the artifact the host test reads. Nothing is
 *            transcribed by hand.
 * @note [zh] 图由与宿主测试相同的节点表搭起来，每个数字都从 `test_package/resources/kat/k7_adapt`
 *            经生成头进来，于是本镜像跑的东西就是宿主测试读的东西。没有一个数字是手抄的。
 * @note [en] The comparisons are `memcmp` on float bits. A tolerance would be the wrong instrument
 *            here: a training loop's failure mode is drift, and every tolerance loose enough to
 *            absorb a different summation order is also loose enough to hide one wrong partial.
 *            `-ffp-contract=off` (see `run_kat.FP_FLAGS`) is what makes bit equality the right bar.
 * @note [zh] 比较是对 float 位型的 `memcmp`。这里用容差是错的仪器：训练循环的失效模式是漂移，而
 *            任何宽到能吸收不同求和顺序的容差，也宽到能盖住一个错偏导。`-ffp-contract=off`
 *            （见 `run_kat.FP_FLAGS`）正是"逐位相等"成立的前提。
 * @since 0.3.0
 */

/* Slot ids and node order mirror `graph_adapt_kat.cpp` exactly; the two files are the two halves of
 * one claim and a divergence between them would be a difference in what is being tested.
 *
 * 槽 id 与节点顺序与 `graph_adapt_kat.cpp` 完全一致；两个文件是同一个主张的两半，它们分叉就等于
 * 被测对象不同。 */
enum {
    K7_X = 0,
    K7_W1 = 1,
    K7_Z1 = 2,
    K7_A1 = 3,
    K7_W2 = 4,
    K7_Z2 = 5,
    K7_A2 = 6,
    K7_W3 = 7,
    K7_Y = 8,
    K7_T = 9,
    K7_NEGT = 10,
    K7_M1 = 11,
    K7_DIFF = 12,
    K7_SQ = 13,
    K7_LOSS = 14,
    K7_SLOTS = 15,
};

static const infr_graph_slot k7_slot_table[K7_SLOTS] = {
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

static const uint32_t k7_fc1_in[2] = {K7_X, K7_W1};
static const uint32_t k7_z1_out[1] = {K7_Z1};
static const uint32_t k7_relu1_in[1] = {K7_Z1};
static const uint32_t k7_a1_out[1] = {K7_A1};
static const uint32_t k7_fc2_in[2] = {K7_A1, K7_W2};
static const uint32_t k7_z2_out[1] = {K7_Z2};
static const uint32_t k7_relu2_in[1] = {K7_Z2};
static const uint32_t k7_a2_out[1] = {K7_A2};
static const uint32_t k7_fc3_in[2] = {K7_A2, K7_W3};
static const uint32_t k7_y_out[1] = {K7_Y};
static const uint32_t k7_scale_in[2] = {K7_T, K7_M1};
static const uint32_t k7_negt_out[1] = {K7_NEGT};
static const uint32_t k7_add_in[2] = {K7_Y, K7_NEGT};
static const uint32_t k7_diff_out[1] = {K7_DIFF};
static const uint32_t k7_square_in[2] = {K7_DIFF, K7_DIFF};
static const uint32_t k7_sq_out[1] = {K7_SQ};
static const uint32_t k7_sum_in[1] = {K7_SQ};
static const uint32_t k7_loss_out[1] = {K7_LOSS};

static const infr_graph_node k7_nodes[9] = {
    {.op = "fc", .inputs = k7_fc1_in, .input_count = 2, .outputs = k7_z1_out, .output_count = 1},
    {.op = "relu", .inputs = k7_relu1_in, .input_count = 1, .outputs = k7_a1_out, .output_count = 1},
    {.op = "fc", .inputs = k7_fc2_in, .input_count = 2, .outputs = k7_z2_out, .output_count = 1},
    {.op = "relu", .inputs = k7_relu2_in, .input_count = 1, .outputs = k7_a2_out, .output_count = 1},
    {.op = "fc", .inputs = k7_fc3_in, .input_count = 2, .outputs = k7_y_out, .output_count = 1},
    {.op = "scale", .inputs = k7_scale_in, .input_count = 2, .outputs = k7_negt_out, .output_count = 1},
    {.op = "add", .inputs = k7_add_in, .input_count = 2, .outputs = k7_diff_out, .output_count = 1},
    {.op = "mul", .inputs = k7_square_in, .input_count = 2, .outputs = k7_sq_out, .output_count = 1},
    {.op = "sum", .inputs = k7_sum_in, .input_count = 1, .outputs = k7_loss_out, .output_count = 1},
};

#define K7_FAIL(status) return (int)(status)

int kat_k7_run(kat_k7_result *result) {
    /* Static, not automatic: a Cortex-M chain runs in a few kilobytes of stack, and these are two
     * fixed legs whose lifetime is the whole call.
     *
     * 用 static 而不是自动变量：Cortex-M 链只有几 KB 栈，而这是两条生命周期为整个调用的固定腿。 */
    static uint8_t persist[KAT_K7_PERSIST_BYTES];
    static uint8_t retain[KAT_K7_RETAIN_BYTES];
    infr_state_region state;
    infr_activation_region activation;
    infr_graph graph;
    infr_status status;
    uint32_t step;

    if (result == NULL) {
        return (int)INFR_ERR_INVALID_ARGUMENT;
    }
    result->missing = 0U;
    result->mismatched = 0U;
    result->compared = 1U;
    result->elements = 75U;
    result->length_index = 0U;

    status = infr_kernel_init();
    if (status != INFR_OK) {
        K7_FAIL(status);
    }
    /* The image certifies the reference tier, and says so rather than relying on the platform
     * default: on a build that carries a vector tier the policy would otherwise become that tier on
     * the first operator call, and the comparison would cross two different summations.
     *
     * 本镜像认证参考档，并且写出来而不是靠平台默认：带向量档的构建上，策略会在第一次算子调用时
     * 变成那一档，比较就会跨两种不同的求和。 */
    status = infr_kernel_set_tier(INFR_TIER_SCALAR);
    if (status != INFR_OK) {
        K7_FAIL(status);
    }
    status = infr_state_init(&state, persist, sizeof persist);
    if (status != INFR_OK) {
        K7_FAIL(status);
    }
    status = infr_activation_init(&activation, retain, sizeof retain);
    if (status != INFR_OK) {
        K7_FAIL(status);
    }
    status = infr_graph_init(&graph, INFR_GRAPH_STEP, k7_slot_table, K7_SLOTS, k7_nodes, 9, NULL,
                             &activation, &state);
    if (status != INFR_OK) {
        K7_FAIL(status);
    }
    status = infr_state_seal(&state);
    if (status != INFR_OK) {
        K7_FAIL(status);
    }

    (void)memcpy(infr_graph_slot_data(&graph, K7_W1), kat_k7_weights0, 24U * sizeof(float));
    (void)memcpy(infr_graph_slot_data(&graph, K7_W2), kat_k7_weights0 + 24, 36U * sizeof(float));
    (void)memcpy(infr_graph_slot_data(&graph, K7_W3), kat_k7_weights0 + 60, 12U * sizeof(float));
    (void)memcpy(infr_graph_slot_data(&graph, K7_X), kat_k7_input, sizeof kat_k7_input);
    (void)memcpy(infr_graph_slot_data(&graph, K7_T), kat_k7_target, sizeof kat_k7_target);
    ((float *)infr_graph_slot_data(&graph, K7_M1))[0] = -1.0F;

    /* Step 1, on its own: the forward value, the update it produces, and the loss after it. One
     * step alone pins the gradient and the update together; forty alone would let a small per-step
     * error hide in the drift.
     *
     * 单独走第一步：前向值、它产生的更新、以及更新后的损失。单步一起钉住梯度与更新；只跑四十步
     * 会让每步的小误差藏进漂移里。 */
    status = infr_graph_forward(&graph);
    if (status != INFR_OK) {
        K7_FAIL(status);
    }
    result->loss_start = *((const float *)infr_graph_slot_data(&graph, K7_LOSS));
    if (memcmp(&result->loss_start, &kat_k7_expect[0], sizeof(float)) != 0) {
        result->mismatched = 1U;
        return (int)INFR_OK;
    }
    ((float *)infr_graph_grad_data(&graph, K7_LOSS))[0] = 1.0F;
    status = infr_graph_backward(&graph);
    if (status != INFR_OK) {
        K7_FAIL(status);
    }
    status = infr_graph_step(&graph, KAT_K7_LR);
    if (status != INFR_OK) {
        K7_FAIL(status);
    }
    /* One buffer per parameter table, compared as bits: 72 floats, and the index of the first
     * disagreement is what the caller gets to see.
     *
     * 每个参数表一块，按位比较：72 个 float，第一个不一致的下标就是调用方能看到的东西。 */
    if (memcmp(infr_graph_slot_data(&graph, K7_W1), &kat_k7_expect[3], 24U * sizeof(float)) != 0 ||
        memcmp(infr_graph_slot_data(&graph, K7_W2), &kat_k7_expect[27], 36U * sizeof(float)) != 0 ||
        memcmp(infr_graph_slot_data(&graph, K7_W3), &kat_k7_expect[63], 12U * sizeof(float)) != 0) {
        result->mismatched = 2U;
        return (int)INFR_OK;
    }
    status = infr_graph_forward(&graph);
    if (status != INFR_OK) {
        K7_FAIL(status);
    }
    if (memcmp(infr_graph_slot_data(&graph, K7_LOSS), &kat_k7_expect[1], sizeof(float)) != 0) {
        result->mismatched = 3U;
        return (int)INFR_OK;
    }

    /* The remaining steps: the same three calls, and the loss has to land where the reference says.
     *
     * 余下的步数：同样的三次调用，损失必须落在参考给出的位置。 */
    for (step = 1U; step < KAT_K7_STEPS; ++step) {
        status = infr_graph_forward(&graph);
        if (status != INFR_OK) {
            K7_FAIL(status);
        }
        ((float *)infr_graph_grad_data(&graph, K7_LOSS))[0] = 1.0F;
        status = infr_graph_backward(&graph);
        if (status != INFR_OK) {
            K7_FAIL(status);
        }
        status = infr_graph_step(&graph, KAT_K7_LR);
        if (status != INFR_OK) {
            K7_FAIL(status);
        }
    }
    status = infr_graph_forward(&graph);
    if (status != INFR_OK) {
        K7_FAIL(status);
    }
    result->loss_final = *((const float *)infr_graph_slot_data(&graph, K7_LOSS));
    if (memcmp(&result->loss_final, &kat_k7_expect[2], sizeof(float)) != 0) {
        result->mismatched = 4U;
        return (int)INFR_OK;
    }

    /* The budget: what the fixture declares is what the run used. A leg that quietly grows fails
     * here, on the target, rather than in a document nobody re-measures.
     *
     * 预算：夹具声明的就是运行用掉的。某个悄悄长大的腿在这里、在目标上失败，而不是在没人重测的
     * 文档里。 */
    result->persist_bytes = infr_state_used(&state);
    result->retain_bytes = infr_activation_used(&activation);
    if (result->persist_bytes != KAT_K7_PERSIST_BYTES || result->retain_bytes != KAT_K7_RETAIN_BYTES) {
        result->mismatched = 5U;
        return (int)INFR_OK;
    }
    result->mismatched = ~0U;
    return (int)INFR_OK;
}
