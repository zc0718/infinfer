// The detector's int8 blob, **imported** rather than hand-built, run to the answer TFLite itself
// gives on the same bytes.
//
// Every other int8 fixture in this tree was produced by a Python script that decided the nodes and
// the scales itself. That proves the format can carry a quantised detector and that the executor
// can run one; it does **not** prove the product path, because a model arriving as a `.tflite` file
// never passes through that script. Here the blob is whatever `tflite_subset.translate()` emits for
// the int8 model TFLite's own converter built (`emit_int8_tflite_baseline.py`), and the expected
// bytes are what TFLite's interpreter answers on the same input.
//
// The tolerance is **one step**, and it is asserted as a bound rather than hidden in a tolerance
// argument: the logistic curve is where the two implementations legitimately differ, because TFLite
// evaluates it with its own integer approximation of `sigmoid` while this library evaluates the fp32
// curve and requantises. Measured on this fixture, 294 of 1,024 box bytes and 35 of 768 score bytes
// move by exactly one; a bound of "at most one" is the statement the two implementations support.
//
// 检测器的 int8 blob **由导入器产出**，并且跑到 TFLite 自己在同一批字节上给出的答案。本仓其它每个
// int8 夹具都由一个自己决定节点与步长的 Python 脚本产出——那证明格式能承载量化检测器、执行器能跑，
// 但**不**证明产品路径，因为以 `.tflite` 到达的模型从不经过那个脚本。这里的 blob 就是导入器为
// TFLite 自己的转换器造出的 int8 模型吐出的东西，期望字节是 TFLite 解释器在同一输入上的答案。
//
// 容差是**一步**，而且写成断言里的界而不是藏在容差参数里：logistic 曲线正是两份实现合法分歧的地方，
// TFLite 用它自己的整数近似算 `sigmoid`，本库算 fp32 曲线再量化。本夹具上实测 1,024 个框字节里
// 294 个、768 个分数字节里 35 个恰好移动一步；"至多一步"是这两份实现支撑得起的陈述。
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <infinfer/infinfer.h>

#include "blob_graph.hpp"

namespace {

std::vector<unsigned char> read_bytes(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    EXPECT_TRUE(stream.good()) << "cannot open " << path;
    return std::vector<unsigned char>(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

std::string fixture_dir() { return std::string(RESOURCES_PATH) + "/kat/detector"; }

} // namespace

TEST(GraphBlobDetectorImportedI8, RunsTheBlobTheImporterWrote) {
    const auto blob = read_bytes(fixture_dir() + "/detector_tflite_i8.blob");
    const auto input = read_bytes(fixture_dir() + "/image_i8.bin");
    const auto want_boxes = read_bytes(fixture_dir() + "/expect_boxes_i8.bin");
    const auto want_scores = read_bytes(fixture_dir() + "/expect_scores_i8.bin");
    ASSERT_EQ(15736U, blob.size());
    ASSERT_EQ(3072U, input.size());
    ASSERT_EQ(1024U, want_boxes.size());
    ASSERT_EQ(768U, want_scores.size());

    // The artifact's identity, pinned: a v3 blob with 71 nodes and 112 slots. A change here is a
    // change in what the importer emits, which is exactly the thing this fixture is about -- so it
    // should be a deliberate edit with a ledger row, not a silent drift.
    // 产物的身份钉住：v3、71 节点、112 槽。这里变了就是导入器吐出的东西变了——正是本夹具的主题，
    // 所以它该是一次带账的刻意修改，而不是悄悄漂移。
    infrb::I8Blob parsed;
    std::string err;
    ASSERT_TRUE(infrb::detail::parse_i8(blob, &parsed, &err)) << err;
    std::uint32_t version = 0;
    std::memcpy(&version, blob.data() + 8, sizeof version);
    EXPECT_EQ(3U, version);
    EXPECT_EQ(71U, parsed.nodes.size());
    EXPECT_EQ(112U, parsed.slots.size());

    std::vector<std::size_t> offsets;
    std::vector<std::int8_t> got_boxes(want_boxes.size(), 0);
    // No liveness reuse: one arena buffer per runtime slot, which is the runner's own placement rule
    // and therefore the figure it will require. 83,948 B is the sum of every runtime slot.
    // 不做存活复用：每个运行期槽一块 arena，也就是读取器自己的放置规则、于是它要求的数字。
    // 83,948 B 是全部运行期槽之和。
    std::vector<unsigned char> arena(83948U, 0);
    alignas(8) std::uint8_t workspace_bytes[262144] = {};
    infr_workspace workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)));

    ASSERT_TRUE(infrb::run_i8(blob, reinterpret_cast<const std::int8_t*>(input.data()), input.size(),
                              got_boxes.data(), got_boxes.size(), &arena, &workspace, &err, &offsets))
        << err;

    const auto compare = [](const std::vector<unsigned char>& want, const std::int8_t* got,
                            const std::string& label) {
        std::size_t differing = 0;
        std::size_t worst = 0;
        for (std::size_t i = 0; i < want.size(); ++i) {
            const int expected = static_cast<int>(static_cast<std::int8_t>(want[i]));
            const int actual = static_cast<int>(got[i]);
            const std::size_t delta = static_cast<std::size_t>(expected > actual ? expected - actual
                                                                                : actual - expected);
            if (delta != 0U) {
                ++differing;
            }
            if (delta > worst) {
                worst = delta;
            }
        }
        // One step is the bound the logistic curve's two implementations support; a failure at 2
        // would mean one of the linear operators has drifted, not the curve. The count is printed
        // rather than asserted: it is the figure M7's ④ is measured by, and a figure nobody prints
        // is a figure nobody can re-take.
        // 一步是 logistic 曲线两份实现支撑得起的界；出现 2 就说明漂的是某个线性算子、不是曲线。
        // 计数只打印、不断言：它是 M7 ④ 的度量值，而没人打印的数字就是没人能复量的数字。
        std::cout << "[" << label << "] " << differing << " of " << want.size() << " differ, worst " << worst
                  << std::endl;
        EXPECT_LE(worst, 1U) << label << ": " << differing << " element(s) differ, worst " << worst;
        return differing;
    };

    compare(want_boxes, got_boxes.data(), "boxes");

    // The scores are not the last node's slot (the graph's last node is the box concatenation), so
    // the reader's own placement table is how they are reached -- the same way the fp32 comparison
    // finds the second output. The slot is named after the model's output tensor, shortened to the
    // format's fifteen characters.
    // 分数不是最后一个节点的槽（图的最后一个节点是框拼接），所以靠读取器自己的放置表去取——与 fp32
    // 对比找第二个输出的方式相同。槽名来自模型的输出张量，被格式的十五字符上限截短。
    const std::int8_t* scores = nullptr;
    for (std::size_t i = 0; i < parsed.slots.size(); ++i) {
        if (std::string(parsed.slots[i].name).rfind("Partitione", 0) == 0) {
            scores = reinterpret_cast<const std::int8_t*>(arena.data() + offsets[i]);
            ASSERT_EQ(768U, infrb::element_count(parsed.slots[i]));
        }
    }
    ASSERT_NE(nullptr, scores) << "the model's second output has no slot";
    compare(want_scores, scores, "scores");

    EXPECT_EQ(0U, infr_workspace_used(&workspace));
}

/* ④ on the **imported** artifact: does its quantisation pick the same boxes as the fp32 graph over
 * 32 inputs?
 *
 * The measurement already exists for the emitter's blob (96.0% against the reference's 93.6%), and
 * it cannot be inherited: this blob is a different graph -- 63 operators with explicit `LOGISTIC`
 * nodes, four-way concat chains, four pads -- carrying a quantisation calibrated on one sample by
 * TFLite's converter rather than one this repository chose. Same network, different numbers, so the
 * criterion gets measured again rather than copied.
 *
 * Both sides run the same `infr_nms_f32` over the same thresholds, so any difference in the selected
 * set comes from quantisation alone. That is the only thing this test is allowed to measure.
 *
 * ④ 在**导入器产物**上的重测：它的量化在 32 张输入上选出的框是否与 fp32 图相同？
 *
 * 发射器那份 blob 已经量过（96.0%，参考实现 93.6%），而那个数不能继承：这份 blob 是另一张图——
 * 63 个算子、显式 `LOGISTIC` 节点、四路拼接链、四个填充——带的量化是 TFLite 转换器在**一个样本**
 * 上标定的，不是本仓自己选的。同一张网络、不同的数字，所以判据要重测而不是抄过来。
 *
 * 两侧跑同一个 `infr_nms_f32`、同样的阈值，所以选中集合的任何差异都只来自量化——那是本用例唯一被
 * 允许测量的东西。
 */
TEST(GraphBlobDetectorImportedI8, PicksTheSameBoxesAsTheFp32GraphOver32Inputs) {
    const std::string dir = fixture_dir();
    const auto fp32_bytes = read_bytes(dir + "/detector.blob");
    const auto int8_bytes = read_bytes(dir + "/detector_tflite_i8.blob");
    const auto image_bytes = read_bytes(dir + "/image.f32");
    ASSERT_FALSE(fp32_bytes.empty());
    ASSERT_FALSE(int8_bytes.empty());
    ASSERT_EQ(1U * 32U * 32U * 3U * sizeof(float), image_bytes.size());

    infrb::Blob fp32{};
    infrb::I8Blob int8{};
    std::string err;
    ASSERT_TRUE(infrb::parse(fp32_bytes, &fp32, &err)) << err;
    ASSERT_TRUE(infrb::detail::parse_i8(int8_bytes, &int8, &err)) << err;

    const auto find_slot = [](const auto& slots, auto match) -> std::uint32_t {
        for (std::uint32_t index = 0; index < slots.size(); ++index) {
            if (match(slots[index])) {
                return index;
            }
        }
        return 0xFFFFFFFFU;
    };
    /* Boxes are the last node's slot (`concat_4`, the DFL sum reshaped to `[1, 256, 4]` elsewhere);
     * the class map is the model's second output, whose name is the output tensor's, shortened to
     * the format's fifteen characters. */
    const std::uint32_t boxes_i8 = find_slot(int8.slots, [](const infrb::I8Slot& slot) {
        return slot.name == "concat_4";
    });
    const std::uint32_t scores_i8 = find_slot(int8.slots, [](const infrb::I8Slot& slot) {
        return std::string(slot.name).rfind("Partitione", 0) == 0;
    });
    ASSERT_NE(0xFFFFFFFFU, boxes_i8);
    ASSERT_NE(0xFFFFFFFFU, scores_i8);

    std::uint32_t input_slot = 0xFFFFFFFFU;
    for (const infrb::I8Node& node : int8.nodes) {
        if (node.op == infrb::kOpInput) {
            input_slot = node.out_slot;
        }
    }
    ASSERT_NE(0xFFFFFFFFU, input_slot);
    const float input_scale = int8.slots[input_slot].scale;
    const float input_zero = static_cast<float>(int8.slots[input_slot].zero_point);

    constexpr std::uint32_t kImages = 32U;
    constexpr std::uint32_t kBoxes = 256U;
    constexpr std::uint32_t kCorners = 4U;
    constexpr std::uint32_t kMaxOut = 32U;
    constexpr float kIou = 0.15F;
    constexpr float kScore = 0.68F;

    std::size_t total_selected = 0U;
    std::size_t total_common = 0U;
    std::size_t same_sets = 0U;
    /* TFLite's own int8 answers on the same 32 images (`emit_detector_int8_variants.py`), scored by
     * the same NMS below. Without this the row compares our int8 artifact against our **fp32**
     * graph, which cannot say whether a gap is our arithmetic or the price of eight bits.
     * 同样 32 张图上 TFLite 自己的 int8 答案（`emit_detector_int8_variants.py`），用下面同一个 NMS
     * 打分。没有它，这一行拿我们的 int8 产物去比**我们的 fp32** 图，就分不清差距是我们的算术还是
     * 8 bit 的代价。 */
    const auto read_sidecar = [&](const char* name) {
        std::ifstream stream(std::string(RESOURCES_PATH) + "/kat/detector/" + name, std::ios::binary);
        return std::vector<unsigned char>((std::istreambuf_iterator<char>(stream)),
                                          std::istreambuf_iterator<char>());
    };
    const std::vector<unsigned char> reference_boxes_i8 = read_sidecar("expect32_boxes_i8.bin");
    const std::vector<unsigned char> reference_scores_i8 = read_sidecar("expect32_scores_i8.bin");
    ASSERT_EQ(static_cast<std::size_t>(kImages) * kBoxes * kCorners, reference_boxes_i8.size())
        << "run emit_detector_int8_variants.py first";
    ASSERT_EQ(static_cast<std::size_t>(kImages) * kBoxes * 3U, reference_scores_i8.size());
    std::size_t reference_selected = 0U;
    std::size_t reference_common = 0U;
    std::size_t exact_box_bytes = 0U;

    for (std::uint32_t sample = 0; sample < kImages; ++sample) {
        /* The same 32 variants the emitter series uses -- a shift of the image, and a sign flip on
         * every other one -- so the two measurements are comparable rather than merely similar.
         * 与发射器那一系列同样的 32 个变体——位移，以及隔一张取负——于是两次测量可以相比，而不只是
         * 相似。 */
        std::vector<float> image = infrb::detector_image_nhwc(image_bytes);
        ASSERT_EQ(1U * 32U * 32U * 3U, image.size());
        if ((sample % 2U) == 1U) {
            for (float& value : image) {
                value = -value;
            }
        }
        if (sample >= 2U) {
            const std::size_t shift = (sample * 7U) % image.size();
            std::rotate(image.begin(), image.begin() + static_cast<std::ptrdiff_t>(shift), image.end());
        }

        /* fp32 side. */
        std::vector<float> fp32_arena(static_cast<std::size_t>(fp32.arena_floats), 0.0F);
        alignas(8) std::uint8_t ws_a[65536] = {};
        infr_workspace ws_fp32{};
        ASSERT_EQ(INFR_OK, infr_workspace_init(&ws_fp32, ws_a, sizeof(ws_a)));
        std::memcpy(infrb::detail::slot_data(fp32, fp32_arena.data(), infrb::input_slot(fp32)),
                    image.data(), image.size() * sizeof(float));
        ASSERT_TRUE(infrb::run(fp32, fp32_arena.data(), fp32_arena.size(), &ws_fp32, &err)) << err;

        /* int8 side: the same image quantised with **the model's own step and zero point** -- whose
         * zero point is -1, so the byte 0 is not the real zero and clamping to `[-127, 127]` would
         * shift every value by one.
         * int8 侧：同一张图按**模型自己的步长与零点**量化——零点是 -1，所以字节 0 不是实值零，而
         * 夹到 `[-127, 127]` 会把每个值移动一格。 */
        std::vector<std::int8_t> quantised(image.size(), 0);
        for (std::size_t i = 0; i < image.size(); ++i) {
            const float value = std::nearbyint(image[i] / input_scale) + input_zero;
            quantised[i] = static_cast<std::int8_t>(std::max(-128.0F, std::min(127.0F, value)));
        }
        std::vector<unsigned char> i8_arena(1U << 18, 0);
        alignas(8) std::uint8_t ws_b[262144] = {};
        infr_workspace ws_i8{};
        ASSERT_EQ(INFR_OK, infr_workspace_init(&ws_i8, ws_b, sizeof(ws_b)));
        std::vector<std::int8_t> i8_out(kBoxes * kCorners, 0);
        std::vector<std::size_t> offsets;
        ASSERT_TRUE(infrb::run_i8(int8_bytes, quantised.data(), quantised.size(), i8_out.data(),
                                  i8_out.size(), &i8_arena, &ws_i8, &err, &offsets))
            << err;

        /* fp32 boxes and the class map, both by name. The class map needs a **prefix run**: the
         * fp32 planner reuses arena buffers by liveness, so after the whole graph has run, that
         * buffer may belong to a later node -- reading it post hoc is how the emitter series
         * reported a score gap that was really two different tensors (G-352).
         * fp32 的框与类分数图，都按名字取。类分数图需要**前缀运行**：fp32 规划器按存活复用 arena，
         * 整张图跑完之后那块缓冲可能已经属于后面的节点——事后去读它，正是发射器那条用例报出过一个
         * 「其实是两个不同张量」的分数差的由来（G-352）。 */
        const auto fp32_boxes_slot = find_slot(fp32.slots, [](const infrb::Slot& slot) {
            return slot.name == "cat_4";
        });
        const auto fp32_scores_slot = find_slot(fp32.slots, [](const infrb::Slot& slot) {
            return slot.name == "conv2d_15";
        });
        ASSERT_NE(0xFFFFFFFFU, fp32_boxes_slot);
        ASSERT_NE(0xFFFFFFFFU, fp32_scores_slot);
        std::vector<float> fp32_boxes(static_cast<std::size_t>(kBoxes) * kCorners, 0.0F);
        std::memcpy(fp32_boxes.data(), infrb::detail::slot_data(fp32, fp32_arena.data(), fp32_boxes_slot),
                    fp32_boxes.size() * sizeof(float));

        std::size_t score_node = fp32.nodes.size();
        for (std::size_t index = 0; index < fp32.nodes.size(); ++index) {
            const infrb::Node& node = fp32.nodes[index];
            for (std::uint32_t k = 0; k < node.out_count; ++k) {
                if (node.refs[node.in_count + k] == fp32_scores_slot) {
                    score_node = index;
                }
            }
        }
        ASSERT_LT(score_node, fp32.nodes.size());
        infrb::Blob prefix = fp32;
        prefix.nodes.resize(score_node + 1U);
        std::vector<float> prefix_arena(static_cast<std::size_t>(prefix.arena_floats), 0.0F);
        alignas(8) std::uint8_t ws_c[65536] = {};
        infr_workspace ws_prefix{};
        ASSERT_EQ(INFR_OK, infr_workspace_init(&ws_prefix, ws_c, sizeof(ws_c)));
        std::memcpy(infrb::detail::slot_data(prefix, prefix_arena.data(), infrb::input_slot(prefix)),
                    image.data(), image.size() * sizeof(float));
        ASSERT_TRUE(infrb::run(prefix, prefix_arena.data(), prefix_arena.size(), &ws_prefix, &err)) << err;
        const float* fp32_score_map =
            infrb::detail::slot_data(prefix, prefix_arena.data(), fp32_scores_slot);
        std::vector<float> fp32_scores(kBoxes, 0.0F);
        for (std::uint32_t box = 0; box < kBoxes; ++box) {
            float best = fp32_score_map[box * 3U];
            for (std::uint32_t c = 1U; c < 3U; ++c) {
                best = std::max(best, fp32_score_map[(box * 3U) + c]);
            }
            fp32_scores[box] = best;
        }

        const float boxes_scale = int8.slots[boxes_i8].scale;
        const float boxes_zp = static_cast<float>(int8.slots[boxes_i8].zero_point);
        const float scores_scale = int8.slots[scores_i8].scale;
        const float scores_zp = static_cast<float>(int8.slots[scores_i8].zero_point);
        std::vector<float> i8_boxes(static_cast<std::size_t>(kBoxes) * kCorners, 0.0F);
        for (std::size_t i = 0; i < i8_boxes.size(); ++i) {
            const auto byte = static_cast<std::int8_t>(i8_arena[offsets[boxes_i8] + i]);
            i8_boxes[i] = (static_cast<float>(byte) - boxes_zp) * boxes_scale;
        }
        std::vector<float> i8_scores(kBoxes, 0.0F);
        for (std::uint32_t box = 0; box < kBoxes; ++box) {
            float best = -1e30F;
            for (std::uint32_t c = 0U; c < 3U; ++c) {
                const auto byte = static_cast<std::int8_t>(i8_arena[offsets[scores_i8] + (box * 3U) + c]);
                best = std::max(best, (static_cast<float>(byte) - scores_zp) * scores_scale);
            }
            i8_scores[box] = best;
        }

        const auto select = [&](const std::vector<float>& boxes, const std::vector<float>& scores) {
            const std::uint32_t box_dims[2] = {kBoxes, kCorners};
            const std::uint32_t score_dims[1] = {kBoxes};
            infr_shape box_shape{};
            infr_shape score_shape{};
            infr_tensor box_tensor{};
            infr_tensor score_tensor{};
            EXPECT_EQ(INFR_OK, infr_shape_init(&box_shape, 2U, box_dims));
            EXPECT_EQ(INFR_OK, infr_shape_init(&score_shape, 1U, score_dims));
            EXPECT_EQ(INFR_OK, infr_tensor_init(&box_tensor, const_cast<float*>(boxes.data()), INFR_DTYPE_F32,
                                                &box_shape));
            EXPECT_EQ(INFR_OK, infr_tensor_init(&score_tensor, const_cast<float*>(scores.data()),
                                                INFR_DTYPE_F32, &score_shape));
            std::vector<std::int32_t> chosen(kMaxOut, -1);
            std::uint32_t count = 0U;
            infr_nms_params params{};
            params.max_output_size = kMaxOut;
            params.iou_threshold = kIou;
            params.score_threshold = kScore;
            std::vector<float> scratch(8192U, 0.0F);
            infr_workspace nms_workspace{};
            EXPECT_EQ(INFR_OK, infr_workspace_init(&nms_workspace, scratch.data(), scratch.size() * sizeof(float)));
            EXPECT_EQ(INFR_OK, infr_nms_f32(&box_tensor, &score_tensor, &params, chosen.data(), &count,
                                            &nms_workspace));
            chosen.resize(count);
            return chosen;
        };

        const std::vector<std::int32_t> fp32_selected = select(fp32_boxes, fp32_scores);
        const std::vector<std::int32_t> i8_selected = select(i8_boxes, i8_scores);

        /* TFLite's own int8 bytes, dequantised with the same records and scored by the same NMS. */
        std::vector<std::int8_t> reference_box_bytes(
            static_cast<std::size_t>(kBoxes) * kCorners, 0);
        const std::size_t box_base = static_cast<std::size_t>(sample) * kBoxes * kCorners;
        for (std::size_t i = 0; i < reference_box_bytes.size(); ++i) {
            reference_box_bytes[i] = static_cast<std::int8_t>(reference_boxes_i8[box_base + i]);
            exact_box_bytes += (reference_box_bytes[i] == i8_out[i]) ? 1U : 0U;
        }
        std::vector<float> reference_boxes(reference_box_bytes.size(), 0.0F);
        for (std::size_t i = 0; i < reference_boxes.size(); ++i) {
            reference_boxes[i] = (static_cast<float>(reference_box_bytes[i]) - boxes_zp) * boxes_scale;
        }
        std::vector<float> reference_scores(kBoxes, 0.0F);
        const std::size_t score_base = static_cast<std::size_t>(sample) * kBoxes * 3U;
        for (std::uint32_t box = 0U; box < kBoxes; ++box) {
            float best = -1e30F;
            for (std::uint32_t c = 0U; c < 3U; ++c) {
                const auto byte = static_cast<std::int8_t>(reference_scores_i8[score_base + (box * 3U) + c]);
                best = std::max(best, (static_cast<float>(byte) - scores_zp) * scores_scale);
            }
            reference_scores[box] = best;
        }
        const std::vector<std::int32_t> reference_selection = select(reference_boxes, reference_scores);

        std::size_t common = 0U;
        for (const std::int32_t index : i8_selected) {
            if (std::find(fp32_selected.begin(), fp32_selected.end(), index) != fp32_selected.end()) {
                ++common;
            }
        }
        for (const std::int32_t index : reference_selection) {
            if (std::find(fp32_selected.begin(), fp32_selected.end(), index) != fp32_selected.end()) {
                ++reference_common;
            }
        }
        /* The **same** denominator as ours: the fp32 graph's own selection count, so the two
         * percentages answer the same question.
         * 与我们用**同一个**分母：fp32 图自己的选择数，于是两个百分比回答的是同一个问题。 */
        reference_selected += fp32_selected.size();
        same_sets += (fp32_selected == i8_selected) ? 1U : 0U;
        total_selected += fp32_selected.size();
        total_common += common;
    }

    /* Same criterion as the emitter series, because it is a property of the network and the NMS
     * parameters rather than of one blob: equality is not the bar (the reference itself gets 0/32
     * identical sets -- the 0.68 threshold turns a 1e-2 difference into membership churn, G-353),
     * and 93.6% is what an implementation nobody here wrote reaches on these inputs.
     * 与发射器那条用例同一个判据，因为它是网络与 NMS 参数的属性、而不是某一份 blob 的：完全一致
     * 从来不是界（参考实现自己也是 0/32 一致——0.68 的阈值把 1e-2 的差放大成成员进出，G-353），
     * 93.6% 是一个不是我们写的实现在这批输入上达到的水平。 */
    ASSERT_GT(total_selected, 0U) << "neither side selected anything; the threshold is wrong, not the model";
    const double overlap = static_cast<double>(total_common) / static_cast<double>(total_selected);
    const double reference_overlap =
        static_cast<double>(reference_common) / static_cast<double>(reference_selected);
    std::cout << "[nms32-import] overlap " << total_common << "/" << total_selected << " = "
              << (100.0 * overlap) << "%, TFLite's own int8 " << reference_common << "/"
              << reference_selected << " = " << (100.0 * reference_overlap) << "%, identical sets "
              << same_sets << "/" << kImages << ", identical box bytes "
              << exact_box_bytes << "/" << (static_cast<std::size_t>(kImages) * kBoxes * kCorners)
              << std::endl;
    /* The bar is **parity with the reference toolchain**, and it is measured rather than hoped for:
     * TFLite's own int8 model, on these 32 images, selects the same 488 of the fp32 graph's 530
     * boxes -- 92.0755%, our figure to four decimals -- while its bytes differ from ours on 27% of
     * the box elements by one step. So the imported artifact is not behind the reference on the
     * metric this row is about; the choices survive the low bits.
     *
     * The 93.6% this row used to quote, and the 1.5-point "gap" it implied, came from dividing the
     * reference's common count by the reference's **own** selection total (481/514) while dividing
     * ours by the fp32 total (488/530) -- two different denominators, so the comparison favoured the
     * reference before it started (G-380). With one denominator the two are identical.
     *
     * The equal-denominator bar is what is asserted; the absolute floor stays as a second line of
     * defence against the whole graph drifting.
     *
     * 这里的界是**与参考工具链持平**，而且是量出来的：TFLite 自己的 int8 模型在这 32 张图上选中了
     * fp32 图那 530 个框里的同样 488 个——92.0755%，与我们四位小数相同——而它的字节在 27% 的框元素上
     * 与我们差一步。于是导入产物在本行关心的度量上并不落后于参考实现：这些选择扛住了低位。
     *
     * 本行原先引的 93.6%、以及由此暗示的 1.5 个点差距，来自把参考的公共数除以**参考自己的**选择总数
     * （481/514），而把我们的除以 fp32 总数（488/530）——两个不同的分母，比较还没开始就偏向参考
     * （G-380）。换成同一个分母，两者完全相同。
     *
     * 断言的是同分母的界；绝对下限留着做第二道防线，防的是整张图漂。 */
    EXPECT_GE(total_common, reference_common)
        << "we must not select fewer of the fp32 graph's boxes than the reference toolchain does";
    EXPECT_NEAR(overlap, reference_overlap, 0.005)
        << "same metric, same denominator; a gap here would be ours";
    EXPECT_GE(overlap, 0.92) << "the absolute floor: 92.08% measured, both implementations";
}
