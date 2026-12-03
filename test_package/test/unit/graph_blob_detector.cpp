// Conan::ImportStart
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

#include "blob_graph.hpp"
// Conan::ImportEnd

/*!
 * @file
 * @brief [en] A whole YOLO-shaped detector -- backbone, SPPF, nearest-neighbour
 *            upsample-plus-concat neck and a distribution-focal head -- decoded out of one blob,
 *            with **two** outputs, compared against the ONNX this repository's importer was handed.
 * @brief [zh] 一整个 YOLO 形状的检测器——骨干、SPPF、最近邻上采样加拼接的颈部、以及分布焦点
 *            头——从一张 blob 里解出来，有**两个**输出，对着本仓库导入器拿到的那份 ONNX 比。
 * @note [en] What it adds to the operator-level tests. Those drive `src/runtime/` with shapes written
 *            by hand and so prove the operators; this one hands an exported graph's arithmetic to
 *            the blob reader, so it proves the **vocabulary**: that a detector can be said in this
 *            format at all. It is the case that found the format wall -- a blob's answer used to be
 *            "the last node's outputs", which can only ever name one tensor, and a detector answers
 *            with `boxes` *and* `scores` (G-304).
 * @note [zh] 它比算子级用例多证明什么。那些用例用 C++ 手写形状驱动 `src/runtime/`，于是证明的
 *            是**算子**；这一条把导出图的算术交给 blob 读取器，所以证明的是**词汇表**：检测器能
 *            不能在这个格式里被说出来。它也正是在这条用例上撞到格式那堵墙的——blob 的答案原本
 *            是"最后一个节点的输出"，那只能说出一个张量，而检测器的答案是 `boxes` **和**
 *            `scores`（G-304）。
 * @note [en] The reference is **ONNX Runtime's own answer**, not the emitting module's:
 *            `emit_detector_case.py` runs the exported graph through `onnxruntime` and records that,
 *            after checking it against torch to `2e-6`. So three things meet at one answer -- the
 *            graph ONNX Runtime computes, the module torch computed, and this reader -- rather than
 *            one of them restating itself.
 * @note [zh] 参考是 **ONNX Runtime 自己的答案**，不是发出它的那个模块的：
 *            `emit_detector_case.py` 用 `onnxruntime` 跑导出图并记录结果，跑之前先对着 torch 核到
 *            `2e-6`。于是三样东西在同一个答案上相遇——ONNX Runtime 算出的图、torch 算出的模块、
 *            以及这个读取器——而不是其中一样自我复述。
 * @since 0.1.0
 */

namespace {

std::string fixture_dir() { return std::string(RESOURCES_PATH) + "/kat/detector"; }

std::vector<std::uint8_t> read_bytes(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    return std::vector<std::uint8_t>((std::istreambuf_iterator<char>(stream)),
                                     std::istreambuf_iterator<char>());
}

std::vector<float> read_floats(const std::string& path) {
    const std::vector<std::uint8_t> raw = read_bytes(path);
    std::vector<float> values(raw.size() / sizeof(float));
    std::memcpy(values.data(), raw.data(), raw.size());
    return values;
}

/* Three significant digits: six decimals prints `0.000000` for everything under half a
 * micro-unit, which reads like "exact" and hides whether the margin is 2e-7 or 8e-6.
 *
 * 三位有效数字：六位小数会把半个微单位以下的一切都印成 `0.000000`，读起来像"精确相等"，看不出
 * 余量是 2e-7 还是 8e-6。 */
std::string brief(double value) {
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%.3g", value);
    return std::string(buffer);
}

/* From the measurement this test prints, not from a round number: the first correct run measured
 * `boxes 1.91e-06, scores 5.96e-08`, so the bound is `1e-5` -- five times the worst one, which is
 * the margin a tolerance is for. An earlier 2e-4 was written before the numbers were known and is
 * gone: a bound a hundred times wider than the measurement stops being a check and becomes a
 * memory of one.
 *
 * 由本用例印出来的那次测量定，不是取整：第一次跑对时量到 `boxes 1.91e-06, scores 5.96e-08`，所以
 * 界取 `1e-5`——最坏值的五倍，这正是容差该有的余量。先前那个 2e-4 是在知道数字之前写的，已经删掉：
 * 比测量宽一百倍的界不再是检查，只是对那次检查的回忆。 */
constexpr double kTolerance = 1e-5;

/* The blob stores NHWC; the reference is the tensor as the exporter recorded it, which is NCHW and
 * flattened. Reading one through the other's index map is the whole of the layout claim, so it is
 * written out rather than hidden: `want` is `(C, H, W)` per row of the batch and `got` is `(H, W, C)`.
 *
 * blob 存 NHWC；参考是导出器记录下来的张量，也就是展平的 NCHW。用一张索引表去读其中一个，正是
 * "布局"这条主张的全部，所以写出来而不是藏起来：`want` 是每批的 `(C, H, W)`，`got` 是 `(H, W, C)`。
 */
/* The caller fills the blob's input in the layout the **blob declares** (NHWC), while every
 * fixture records the tensor the way the exporter saw it (NCHW). Copying one into the other
 * element for element is the mistake this helper exists to prevent: it was made once here, and it
 * does not fail loudly -- the first convolution came out with a 0.89 error on a tensor whose own
 * maximum was 0.79, which reads like a broken kernel rather than a transposed input.
 *
 * 调用方按**blob 声明**的布局（NHWC）填输入，而每个夹具记录的是"导出器看到的张量"（NCHW）。逐元素
 * 把后者抄进前者正是这个助手要防的错误：这里犯过一次，而且它不会响——第一个卷积在自身最大值 0.79
 * 的张量上给出 0.89 的误差，读起来像算子坏了，而不是输入转置了。
 */
void fill_nhwc(float* destination, const std::vector<float>& source_nchw, std::size_t channels,
               std::size_t height, std::size_t width) {
    for (std::size_t c = 0U; c < channels; ++c) {
        for (std::size_t h = 0U; h < height; ++h) {
            for (std::size_t w = 0U; w < width; ++w) {
                destination[(((h * width) + w) * channels) + c] =
                    source_nchw[((c * height) + h) * width + w];
            }
        }
    }
}

double worst_nhwc_gap(const std::vector<float>& want, std::size_t channels, std::size_t height,
                      std::size_t width, const float* got, double tolerance, std::size_t* first) {
    double worst = 0.0;
    bool found = false;
    for (std::size_t c = 0U; c < channels; ++c) {
        for (std::size_t h = 0U; h < height; ++h) {
            for (std::size_t w = 0U; w < width; ++w) {
                const std::size_t want_index = ((c * height) + h) * width + w;
                const std::size_t got_index = (((h * width) + w) * channels) + c;
                const double gap = std::fabs(static_cast<double>(want[want_index]) - got[got_index]);
                if (gap > worst) {
                    worst = gap;
                }
                if (gap > tolerance && !found) {
                    found = true;
                    *first = got_index;
                }
            }
        }
    }
    if (!found) {
        *first = 0U;
    }
    return worst;
}

/* One run of the fixture, with everything still alive: the blob owns its bytes, the arena owns the
 * runtime slots, and the two declared outputs are indices into `blob.slots`. Two tests need this and
 * a second copy of the setup would be a second place to forget `fill_nhwc` in.
 *
 * 夹具的一次运行，且一切仍活着：blob 持有自己的字节、arena 持有运行期槽、两个声明输出是
 * `blob.slots` 的下标。两条用例都需要它，而把这段设置抄第二遍就等于多一个忘记 `fill_nhwc` 的地方。
 */
struct detector_run {
    infrb::Blob blob;
    std::vector<float> arena;
    std::vector<std::uint32_t> outputs;
    std::size_t workspace_left = 0U;
};

bool run_detector(detector_run* out, std::string* err) {
    const std::vector<std::uint8_t> blob_bytes = read_bytes(fixture_dir() + "/detector.blob");
    const std::vector<float> image = read_floats(fixture_dir() + "/image.f32");
    if (blob_bytes.empty() || image.size() != 3U * 32U * 32U) {
        *err = "the fixture is missing; run .github/project/qa/prep/emit_detector_case.py";
        return false;
    }
    if (!infrb::parse(blob_bytes, &out->blob, err)) {
        return false;
    }
    const std::vector<std::uint32_t> inputs = infrb::graph_inputs(out->blob);
    if (inputs.size() != 1U) {
        *err = "the detector takes exactly one caller buffer";
        return false;
    }
    out->arena.assign(out->blob.arena_floats + 8U, 0.0F);
    alignas(8) std::uint8_t workspace_bytes[8192] = {};
    infr_workspace workspace{};
    if (infr_workspace_init(&workspace, workspace_bytes, sizeof(workspace_bytes)) != INFR_OK) {
        *err = "infr_workspace_init failed";
        return false;
    }
    fill_nhwc(infrb::detail::slot_data(out->blob, out->arena.data(), inputs[0]), image, 3U, 32U,
              32U);
    if (!infrb::run(out->blob, out->arena.data(), out->arena.size(), &workspace, err)) {
        return false;
    }
    out->outputs = infrb::output_slots(out->blob);
    out->workspace_left = infr_workspace_used(&workspace);
    return true;
}

} // namespace

TEST(GraphBlobDetector, TheWholeDetectorRunsAndDeclaresBothOfItsAnswers) {
    const std::vector<float> want_boxes = read_floats(fixture_dir() + "/boxes.f32");
    const std::vector<float> want_scores = read_floats(fixture_dir() + "/scores.f32");
    ASSERT_EQ(16U * 16U * 4U, want_boxes.size()) << "256 grid cells, corner order";
    ASSERT_EQ(3U * 16U * 16U, want_scores.size()) << "three classes on the 16x16 strided grid";

    detector_run run;
    std::string err;
    ASSERT_TRUE(run_detector(&run, &err)) << err;
    infrb::Blob& blob = run.blob;

    /* The graph ends in a **declaration** and not in arithmetic: an `output` node names the slots
     * that are the answer and computes nothing. A reader that ran it as an operator, or that took
     * "the last node's outputs" anyway, would report an empty answer -- and an empty answer is
     * exactly what an all-zero arena looks like, so the shape is asserted rather than assumed.
     *
     * 图以一次**声明**收尾而不是以算术收尾：`output` 节点点名哪些槽是答案，本身不算任何东西。
     * 把它当算子跑、或者照旧取"最后一个节点的输出"的读取器会报出一个空答案——而空答案正是全零
     * arena 的样子，所以形状要断言而不是假定。 */
    ASSERT_FALSE(blob.nodes.empty());
    const infrb::Node& declaration = blob.nodes.back();
    EXPECT_EQ(infrb::kOpOutput, declaration.op);
    EXPECT_EQ(2, static_cast<int>(declaration.in_count)) << "boxes and scores";
    EXPECT_EQ(0, static_cast<int>(declaration.out_count)) << "a declaration computes nothing";

    const std::vector<std::uint32_t> declared = infrb::output_slots(blob);
    ASSERT_EQ(2U, declared.size());

    /* The two slots are asserted by the **extents the blob declares**, not by the names the exporter
     * gave them. `torch.onnx.export(output_names=["boxes", "scores"])` does name the graph's
     * outputs, but both names hang off a trailing `Reshape` or a `Sigmoid`, and this importer treats
     * an element-preserving reshape and a fused sigmoid as **aliases** -- neither is an operator in
     * this format, both are renames of a tensor that already exists. So the slots carry the names of
     * the tensors that actually hold the bytes, and what the blob promises about them is their
     * extents: `boxes` is the ONNX `(1,16,16,4)` tensor whose NHWC image is `(1,16,4,16)`, and
     * `scores` is the ONNX `(1,3,16,16)` whose image is `(1,16,16,3)`.
     *
     * 两个槽是按 **blob 声明的尺寸** 断言的，不是按导出器给的名字。`torch.onnx.export` 的
     * `output_names` 确实给图输出起了名，但两个名字都挂在一个末尾的 `Reshape` 或 `Sigmoid` 上，
     * 而本导入器把"保元素个数的 reshape"和"被融合的 sigmoid"当作**别名**——两者都不是本格式里的
     * 算子，都是已经有字节的那个张量的改名。于是槽带着真正持有字节的张量的名字，而 blob 对它们的
     * 承诺是尺寸：`boxes` 是 ONNX 的 `(1,16,16,4)`、其 NHWC 像是 `(1,16,4,16)`；`scores` 是
     * ONNX 的 `(1,3,16,16)`、其像是 `(1,16,16,3)`。 */
    const infrb::Slot& box_slot = blob.slots[declared[0]];
    const infrb::Slot& score_slot = blob.slots[declared[1]];
    ASSERT_EQ(4U, box_slot.rank);
    ASSERT_EQ(4U, score_slot.rank);
    EXPECT_EQ(1U, box_slot.dims[0]);
    EXPECT_EQ(16U, box_slot.dims[1]);
    EXPECT_EQ(4U, box_slot.dims[2]);
    EXPECT_EQ(16U, box_slot.dims[3]);
    EXPECT_EQ(1U, score_slot.dims[0]);
    EXPECT_EQ(16U, score_slot.dims[1]);
    EXPECT_EQ(16U, score_slot.dims[2]);
    EXPECT_EQ(3U, score_slot.dims[3]);

    /* One caller buffer, and it is the image: the detector's three inputs are all pixels.
     *
     * 一个调用方缓冲区，而且是图像：检测器的三个输入都是像素。 */
    const std::vector<std::uint32_t> inputs = infrb::graph_inputs(blob);
    ASSERT_EQ(1U, inputs.size());
    EXPECT_EQ("image", blob.slots[inputs[0]].name);
    ASSERT_EQ(3U * 32U * 32U, infrb::detail::slot_floats(blob.slots[inputs[0]]));

    /* The DFL head runs its expectation conv on each of the four sides, so one initializer is
     * named by four nodes. It must therefore be **one** slot: the record refers to operands by
     * index, and the version that declared it per node died with "this tensor is produced twice"
     * -- which reads like a graph defect and was an importer defect (G-304). The slot name is
     * truncated to the 16 bytes the record allots (`head.expec~687a`, with a hash so two long
     * names cannot collide), so this is asserted on the shared **index** and only the prefix of
     * the name.
     *
     * DFL 头对四侧各跑一次期望卷积，所以有一个 initializer 被四个节点点名。它因此必须是**一个**
     * 槽：记录按下标引用操作数，而"每节点各声明一次"的版本死于"这个张量被生产了两次"——那读起来
     * 像图缺陷，其实是导入器缺陷（G-304）。槽名被截到记录给的 16 字节（`head.expec~687a`，带一段
     * 哈希好让两个长名字不会撞），所以这里断言的是共享的**下标**、名字只断言前缀。 */
    std::vector<std::pair<std::uint32_t, std::uint32_t>> weight_uses;
    for (const auto& node : blob.nodes) {
        if (node.op != infrb::kOpConv2d) {
            continue;
        }
        const std::uint32_t weight = node.refs[1];
        bool seen = false;
        for (auto& entry : weight_uses) {
            if (entry.first == weight) {
                ++entry.second;
                seen = true;
            }
        }
        if (!seen) {
            weight_uses.emplace_back(weight, 1U);
        }
    }
    std::uint32_t shared_uses = 0U;
    std::string shared_name;
    for (const auto& entry : weight_uses) {
        if (entry.second > shared_uses) {
            shared_uses = entry.second;
            shared_name = blob.slots[entry.first].name;
        }
    }
    EXPECT_EQ(4U, shared_uses) << "four sides, one weight";
    EXPECT_EQ(0U, shared_name.find("head.expec")) << shared_name;

    EXPECT_EQ(0U, run.workspace_left) << "nothing may be left reserved";

    /* Both answers, element by element. The blob stores NHWC while every fixture reference is the
     * tensor as the exporter recorded it, which is NCHW -- so comparing them means reading one of
     * them through the other's index map. Doing that here rather than in the emitter keeps the
     * reference plain ("this is what the graph answered") and puts the layout claim where it can
     * be argued with.
     *
     * 两个答案都逐元素比。blob 存 NHWC，而每个夹具参考都是"导出器记录下来的张量"，也就是 NCHW——
     * 所以比它们意味着用一张索引表去读其中一个。放在这里而不是生成器里，可以让参考保持朴素（"这就
     * 是图答出的东西"），并把布局的主张放到可以被反驳的地方。
     *
     * The tolerance was set from the measurement printed below and not picked: the two paths differ
     * in accumulation order through sixty-odd nodes, so the interesting part is that the number
     * stays where it is, not that it is under a bound.
     *
     * 容差由下面印出的那次测量定、不是挑的：两条路径在六十多个节点上累积顺序不同，所以有意思的是
     * 这个数**停在哪里**，而不是它小于某个界。 */
    const float* got_boxes = infrb::detail::slot_data(blob, run.arena.data(), declared[0]);
    const float* got_scores = infrb::detail::slot_data(blob, run.arena.data(), declared[1]);
    std::size_t first_boxes = 0U;
    std::size_t first_scores = 0U;
    double worst_boxes = worst_nhwc_gap(want_boxes, 16U, 16U, 4U, got_boxes, kTolerance, &first_boxes);
    EXPECT_LE(worst_boxes, kTolerance) << "boxes: first disagreement at flat NHWC index " << first_boxes;
    double worst_scores =
        worst_nhwc_gap(want_scores, 3U, 16U, 16U, got_scores, kTolerance, &first_scores);
    EXPECT_LE(worst_scores, kTolerance) << "scores: first disagreement at flat NHWC index " << first_scores;
    RecordProperty("boxes_max_abs_diff", brief(worst_boxes));
    RecordProperty("scores_max_abs_diff", brief(worst_scores));
    std::cout << "detector: max abs(blob - onnxruntime) = boxes " << brief(worst_boxes)
              << ", scores " << brief(worst_scores) << "\n";
}

TEST(GraphBlobDetector, TheGraphsBoxesGoThroughTheHostFrontEndToTflitesIndices) {
    /* This is the half a detector library actually owes: the graph answers with `boxes` and per-class
     * `scores`, the **host** takes one score per box, and NMS turns that into a list of indices.
     * Every piece of it now has an owner -- the graph is the blob, the class max is the host's (a
     * `ReduceMax` the format does not have and should not grow), and the selection is
     * `infr_nms_f32` -- so this test is the seam between them, and a seam is where things go
     * missing.
     *
     * 这是检测库真正欠下的那一半：图答出 `boxes` 与每类 `scores`，**宿主**取每框一个分数，NMS 把它
     * 变成一张下标表。每一块现在都有主了——图就是那张 blob，类间最大归宿主（格式没有、也不该长出一个
     * `ReduceMax`），选择是 `infr_nms_f32`——所以这条用例是它们之间的缝，而东西正是从缝里漏掉的。
     *
     * The expectation is not ours alone: `emit_detector_case.py` asks this repository's greedy
     * `reference()` **and** TFLite's builtin `NON_MAX_SUPPRESSION_V4` kernel on these exact boxes and
     * scores, and refuses to write the file unless they agree. So a failure here is either this
     * library or a disagreement between two independent implementations -- and the latter would have
     * been caught before the fixture existed.
     *
     * 期望不只来自我们自己：`emit_detector_case.py` 在这些**同一批**框与分数上问了本仓的贪心
     * `reference()` **和** TFLite 的内建 `NON_MAX_SUPPRESSION_V4`，两者不一致就拒绝写文件。于是这里
     * 失败要么是本库的问题，要么是两份独立实现的分歧——而后者在夹具存在之前就已经被挡住了。 */
    const std::vector<std::uint8_t> raw = read_bytes(fixture_dir() + "/nms_expect.bin");
    ASSERT_FALSE(raw.empty()) << "the fixture is emitted by "
                                 ".github/project/qa/prep/emit_detector_case.py";
    /* The file carries the **question** (bound and both thresholds) as well as the answer, so a test
     * cannot run a different NMS from the one the answer was computed for and still call it a match.
     *
     * 文件里带着**问题**（上界与两个阈值）和答案，于是用例跑不了一个与答案不对应的 NMS 却仍称之为
     * "对上了"。 */
    ASSERT_GE(raw.size(), 16U);
    std::uint32_t max_output_size = 0U;
    float iou_threshold = 0.0F;
    float score_threshold = 0.0F;
    std::uint32_t want_count = 0U;
    std::memcpy(&max_output_size, raw.data(), sizeof(max_output_size));
    std::memcpy(&iou_threshold, raw.data() + 4, sizeof(iou_threshold));
    std::memcpy(&score_threshold, raw.data() + 8, sizeof(score_threshold));
    std::memcpy(&want_count, raw.data() + 12, sizeof(want_count));
    ASSERT_EQ(16U + (max_output_size * sizeof(std::int32_t)), raw.size());
    ASSERT_GT(max_output_size, 0U);
    ASSERT_LE(want_count, max_output_size);

    detector_run run;
    std::string err;
    ASSERT_TRUE(run_detector(&run, &err)) << err;
    ASSERT_EQ(2U, run.outputs.size());
    const infrb::Blob& blob = run.blob;

    /* The two outputs are read back in the orientation the graph answers in, and that is the whole
     * layout claim of this test: the blob stores NHWC, so its `boxes` slot (`[1,16,4,16]` here) is
     * the NHWC image of the ONNX `(1,16,16,4)` tensor, and its `scores` slot (`[1,16,16,3]`) is the
     * image of `(1,3,16,16)`. Undoing that permutation is what makes the numbers comparable to
     * `boxes.f32`, and the same permutation is applied to `scores` and `boxes` so a mistake cannot
     * cancel.
     *
     * 两个输出按图的回答方向读回来，而这正是本用例的布局主张：blob 存 NHWC，所以它的 `boxes` 槽
     * （这里是 `[1,16,4,16]`）是 ONNX `(1,16,16,4)` 的 NHWC 像，`scores` 槽（`[1,16,16,3]`）是
     * `(1,3,16,16)` 的像。把这个置换还原回去，数字才与 `boxes.f32` 可比；而 `scores` 与 `boxes`
     * 用的是**同一个**置换，于是某个地方写错不会互相抵消。 */
    constexpr std::size_t kGrid = 16U;
    constexpr std::size_t kClasses = 3U;
    constexpr std::size_t kCorners = 4U;
    constexpr std::size_t kBoxes = kGrid * kGrid;
    const float* boxes_nhwc = infrb::detail::slot_data(run.blob, run.arena.data(), run.outputs[0]);
    const float* scores_nhwc = infrb::detail::slot_data(run.blob, run.arena.data(), run.outputs[1]);
    ASSERT_EQ(kGrid, blob.slots[run.outputs[0]].dims[1]);
    ASSERT_EQ(kCorners, blob.slots[run.outputs[0]].dims[2]);
    ASSERT_EQ(kGrid, blob.slots[run.outputs[0]].dims[3]);
    ASSERT_EQ(kGrid, blob.slots[run.outputs[1]].dims[1]);
    ASSERT_EQ(kClasses, blob.slots[run.outputs[1]].dims[3]);

    /* `boxes` as the front-end wants them: one row of `[y1, x1, y2, x2]` per candidate, in the
     * graph's own order. The blob's index for corner `k` of grid cell `(y, x)` is
     * `((y*4 + k) * 16 + x)`, because the slot's axes are (N, y, corner, x).
     *
     * 前端要的 `boxes`：每个候选一行 `[y1, x1, y2, x2]`，按图自己的顺序。blob 里网格格 `(y, x)`
     * 的第 `k` 个角那条下标是 `((y*4 + k) * 16 + x)`，因为槽的轴是（N, y, 角, x）。 */
    std::vector<float> boxes(kBoxes * kCorners);
    for (std::size_t y = 0U; y < kGrid; ++y) {
        for (std::size_t x = 0U; x < kGrid; ++x) {
            for (std::size_t k = 0U; k < kCorners; ++k) {
                boxes[(((y * kGrid) + x) * kCorners) + k] = boxes_nhwc[(((y * kCorners) + k) * kGrid) + x];
            }
        }
    }
    /* And the class max, taken here and not in the graph: `ultralytics` takes it here too, right
     * before NMS, and a graph that did it would need a `ReduceMax` this format deliberately does not
     * carry (G-302). The slot's axes are (N, y, x, class), so the max is over the **last** one.
     *
     * 还有类间最大，在这里取而不是在图里：`ultralytics` 也是在 NMS 之前那一处取，而放进图里就需要
     * 一个本格式刻意不带的 `ReduceMax`（G-302）。槽的轴是（N, y, x, 类），所以最大值在**最后**一条
     * 轴上取。 */
    std::vector<float> box_scores(kBoxes, -3.4e38F);
    for (std::size_t y = 0U; y < kGrid; ++y) {
        for (std::size_t x = 0U; x < kGrid; ++x) {
            const std::size_t base = ((y * kGrid) + x) * kClasses;
            float best = scores_nhwc[base];
            for (std::size_t c = 1U; c < kClasses; ++c) {
                if (scores_nhwc[base + c] > best) {
                    best = scores_nhwc[base + c];
                }
            }
            box_scores[(y * kGrid) + x] = best;
        }
    }

    const std::uint32_t box_dims[2] = {static_cast<std::uint32_t>(kBoxes), kCorners};
    const std::uint32_t score_dims[1] = {static_cast<std::uint32_t>(kBoxes)};
    infr_shape box_shape{};
    infr_shape score_shape{};
    infr_tensor box_tensor{};
    infr_tensor score_tensor{};
    ASSERT_EQ(INFR_OK, infr_shape_init(&box_shape, 2U, box_dims));
    ASSERT_EQ(INFR_OK, infr_shape_init(&score_shape, 1U, score_dims));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&box_tensor, boxes.data(), INFR_DTYPE_F32, &box_shape));
    ASSERT_EQ(INFR_OK, infr_tensor_init(&score_tensor, box_scores.data(), INFR_DTYPE_F32, &score_shape));

    std::vector<std::int32_t> selected(max_output_size, -1);
    std::uint32_t count = 0U;
    infr_nms_params params{};
    params.max_output_size = max_output_size;
    params.iou_threshold = iou_threshold;
    params.score_threshold = score_threshold;
    std::vector<float> scratch(8192U, 0.0F);
    infr_workspace nms_workspace{};
    ASSERT_EQ(INFR_OK, infr_workspace_init(&nms_workspace, scratch.data(),
                                           scratch.size() * sizeof(float)));
    ASSERT_EQ(INFR_OK, infr_nms_f32(&box_tensor, &score_tensor, &params, selected.data(), &count,
                                    &nms_workspace))
        << "the detector's own boxes and scores must be accepted";
    EXPECT_EQ(0U, infr_workspace_used(&nms_workspace)) << "the sort buffer must be handed back";

    /* The count first, because a count alone already says whether the two implementations agree
     * about **how many** boxes survived, which is the part a wrong threshold or a wrong IoU direction
     * moves first.
     *
     * 先比计数，因为计数本身已经说明两份实现是否同意"**几个**框活下来了"——而阈值写错或 IoU 方向
     * 写反时，动的正是这个数。 */
    EXPECT_EQ(want_count, count) << "TFLite's kernel kept " << want_count << " of " << kBoxes;
    const std::int32_t* expected = reinterpret_cast<const std::int32_t*>(raw.data() + 16);
    for (std::uint32_t i = 0U; i < max_output_size; ++i) {
        EXPECT_EQ(expected[i], selected[i]) << "index " << i << " of " << max_output_size;
    }
    std::cout << "detector front-end: nms kept " << count << " of " << kBoxes
              << " (iou " << iou_threshold << ", score " << score_threshold << ")\n";
}
