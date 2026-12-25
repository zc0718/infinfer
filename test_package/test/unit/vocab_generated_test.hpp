// Generated from src/spec/vocab.yml by .github/project/vocab_gen.py.
// manifest-sha256: d0512cd0ebb96936e29f88f34da71390c1ce7d7bdee9fe715e0d834839f8a7fa
// Do not edit by hand; run `.github/project/vocab_gen.py --write` after changing the manifest.
#ifndef INFR_TEST_VOCAB_GENERATED_HPP
#define INFR_TEST_VOCAB_GENERATED_HPP

#include <cstdint>

namespace infrb {

constexpr std::uint8_t kOpInput = 0;
constexpr std::uint8_t kOpConv2d = 1;
constexpr std::uint8_t kOpMaxPool2d = 2;
constexpr std::uint8_t kOpMeanHw = 3;
constexpr std::uint8_t kOpFc = 4;
constexpr std::uint8_t kOpMul = 5;
constexpr std::uint8_t kOpAdd = 6;
constexpr std::uint8_t kOpSlice = 7;
constexpr std::uint8_t kOpTranspose = 8;
constexpr std::uint8_t kOpConcat = 9;
constexpr std::uint8_t kOpResize = 10;
constexpr std::uint8_t kOpSoftmax = 11;
constexpr std::uint8_t kOpLayerNorm = 12;
constexpr std::uint8_t kOpLstm = 13;
constexpr std::uint8_t kOpSub = 14;
constexpr std::uint8_t kOpMaximum = 15;
constexpr std::uint8_t kOpMinimum = 16;
constexpr std::uint8_t kOpDiv = 17;
constexpr std::uint8_t kOpPad = 18;
constexpr std::uint8_t kOpLstmFused = 19;
constexpr std::uint8_t kOpTransposeConv = 20;
constexpr std::uint8_t kOpSvdf = 21;
constexpr std::uint8_t kOpEmbedding = 22;
constexpr std::uint8_t kOpAttention = 23;
constexpr std::uint8_t kOpAttentionCache = 24;
constexpr std::uint8_t kOpRmsNorm = 25;
constexpr std::uint8_t kOpRope = 26;
constexpr std::uint8_t kOpNms = 27;
constexpr std::uint8_t kOpOutput = 28;
constexpr std::uint8_t kOpActivation = 29;
constexpr std::uint8_t kOpQuantize = 30;
constexpr std::uint8_t kOpDequantize = 31;
constexpr std::uint8_t kOpMatmul = 32;
constexpr std::uint8_t kOpLeakyRelu = 33;
constexpr std::uint8_t kOpLut = 34;
constexpr std::uint8_t kOpDequantizeI4 = 35;
constexpr std::uint8_t kOpSplit = 36;
constexpr std::uint8_t kOpStatefulScan = 37;
constexpr std::uint8_t kOpSparseConditional = 38;
constexpr std::uint8_t kOpGather = 39;

constexpr std::uint32_t kDtypeF32 = 1;
constexpr std::uint32_t kDtypeI8 = 2;
constexpr std::uint32_t kDtypeI32 = 3;

} // namespace infrb

#endif // INFR_TEST_VOCAB_GENERATED_HPP
