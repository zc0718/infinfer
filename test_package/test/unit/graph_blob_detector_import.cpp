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

#include <cstdint>
#include <cstring>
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
        // would mean one of the linear operators has drifted, not the curve.
        // 一步是 logistic 曲线两份实现支撑得起的界；出现 2 就说明漂的是某个线性算子、不是曲线。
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
