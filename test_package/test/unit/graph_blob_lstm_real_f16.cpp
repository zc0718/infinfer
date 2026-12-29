/*!
 * @file
 * @brief [en] A real trained LSTM in F16 storage through the product v7 blob reader and executor.
 * @brief [zh] 真实训练 LSTM 的 F16 存储经产品 v7 blob 读取器与执行器端到端运行。
 * @note [en] The weights are the public ``trained_lstm.tflite`` translation converted by
 *            ``emit_lstm_real_f16.py``; the reference is computed from the F16-decoded weights.
 * @note [zh] 权重来自公开的 ``trained_lstm.tflite`` 翻译并由 ``emit_lstm_real_f16.py`` 转换；
 *            参考由 F16 解码后的权重算出。
 * @since 0.1.0
 */

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <infinfer/infinfer.h>

#include "blob_real_runner.hpp"
#include "fixture_io.hpp"

namespace {

constexpr const char* kFixture = "/kat/lstm_real_f16";

} // namespace

TEST(GraphBlobLstmRealF16, RunsTheF16TranslatedModel) {
    const std::string dir = std::string(RESOURCES_PATH) + kFixture;
    const std::vector<std::uint8_t> input_bytes = read_bytes(dir + "/input.bin");
    run_real_lstm_blob(dir, input_bytes.data(), input_bytes.size(), 784U * 2U, true, 0.01);
}
