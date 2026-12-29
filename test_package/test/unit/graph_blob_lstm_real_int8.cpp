/*!
 * @ingroup group_test
 * @file
 * @brief [en] Real public INT8 LSTM weights stored as int8 and dequantized at graph boundaries.
 * @brief [zh] 真实公开 INT8 LSTM 权重以 int8 存储并在图边界反量化。
 * @note [en] The weight bytes come from ``trained_lstm_int8.tflite`` and are dequantized by
 *            ``dequantize`` nodes before the F32 fused-LSTM/FC/softmax graph; activations stay F32.
 * @note [zh] 权重字节来自 ``trained_lstm_int8.tflite``，在 F32 融合 LSTM/FC/softmax 图之前由
 *            ``dequantize`` 节点反量化；激活保持 F32。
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

constexpr const char* kFixture = "/kat/lstm_real_int8";

} // namespace

TEST(GraphBlobLstmRealInt8, RunsTheWeightOnlyInt8TranslatedModel) {
    const std::string dir = std::string(RESOURCES_PATH) + kFixture;
    const std::vector<float> input = read_floats(dir + "/input.bin");
    run_real_lstm_blob(dir, input.data(), input.size() * sizeof(float), 784U * sizeof(float), false, 1e-3);
}
