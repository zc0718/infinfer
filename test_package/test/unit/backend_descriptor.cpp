// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include <infinfer/infinfer.h>
#include <infinfer/runtime/backend.h>
// Conan::ImportEnd

/*!
 * @ingroup group_vendor
 * @file backend_descriptor.cpp
 * @brief [en] Static backend/tier descriptors and their capability query (H-05).
 * @brief [zh] 静态后端/档位描述符及其能力查询（H-05）。
 * @note [en] The unit test runs in both upstream configurations: with a vendor
 * off the vendor descriptor is still discoverable, but queries answer
 * `NOT_IMPLEMENTED`; with the vendor compiled in the representative cell answers
 * `OK`. That is the difference between "not built" and "not declared".
 * @note [zh] 该单测在两种上游配置下都运行：厂商关掉时厂商描述符仍可被发现，但查询答
 * `NOT_IMPLEMENTED`；厂商编进来后代表格答 `OK`。这正是"没编进来"与"没声明"的差别。
 * @since 0.1.0
 */

namespace {

infr_shape shape_of(std::uint32_t rank) {
  infr_shape shape{};
  shape.rank = rank;
  for (std::uint32_t axis = 0U; axis < rank && axis < INFR_TENSOR_MAX_RANK; ++axis) {
    shape.dims[axis] = axis == 0U ? 1U : 4U;
  }
  return shape;
}

infr_backend_query query_of(const char *op, infr_dtype dtype,
                            infr_quant_kind quant, const infr_shape *shape,
                            infr_backend_layout layout) {
  infr_backend_query query{};
  query.struct_size = static_cast<std::uint32_t>(sizeof(query));
  query.op = op;
  query.dtype = dtype;
  query.quant = quant;
  query.shape = shape;
  query.layout = layout;
  query.quant_params = nullptr;
  return query;
}

} // namespace

TEST(BackendDescriptor, StaticTableIsVersionedAndNamed) {
  const std::uint32_t count = infr_backend_descriptor_count();
  ASSERT_GT(count, 0U);
  for (std::uint32_t index = 0U; index < count; ++index) {
    const infr_backend_descriptor *descriptor =
        infr_backend_descriptor_at(index);
    ASSERT_NE(nullptr, descriptor);
    EXPECT_EQ(static_cast<std::uint32_t>(sizeof(infr_backend_descriptor)),
              descriptor->struct_size);
    EXPECT_EQ(INFR_BACKEND_DESCRIPTOR_VERSION, descriptor->version);
    ASSERT_NE(nullptr, descriptor->name);
    EXPECT_NE('\0', descriptor->name[0]);
    EXPECT_NE(nullptr, descriptor->query);
    EXPECT_EQ(0U, descriptor->reserved);
    EXPECT_EQ(descriptor, infr_backend_descriptor_find(descriptor->name));
  }
  EXPECT_EQ(nullptr, infr_backend_descriptor_at(count));
  EXPECT_EQ(nullptr, infr_backend_descriptor_find("no_such_backend"));
  EXPECT_NE(nullptr, infr_backend_descriptor_find("scalar"));
  EXPECT_NE(nullptr, infr_backend_descriptor_find("cmsis_nn"));
  EXPECT_NE(nullptr, infr_backend_descriptor_find("xnnpack"));
}

TEST(BackendDescriptor, LifecycleFieldsMatchHandleContract) {
  const std::uint32_t count = infr_backend_descriptor_count();
  for (std::uint32_t index = 0U; index < count; ++index) {
    const infr_backend_descriptor *descriptor =
        infr_backend_descriptor_at(index);
    ASSERT_NE(nullptr, descriptor);
    const bool has_any = descriptor->prepare != nullptr ||
                         descriptor->run != nullptr ||
                         descriptor->release != nullptr;
    const bool has_all = descriptor->prepare != nullptr &&
                         descriptor->run != nullptr &&
                         descriptor->release != nullptr;
    EXPECT_EQ(has_any, has_all) << descriptor->name;
    EXPECT_EQ(descriptor->handle_bytes > 0U, has_all) << descriptor->name;
    EXPECT_NE(0U, descriptor->handle_alignment) << descriptor->name;
    EXPECT_EQ(0U, descriptor->handle_alignment &
                      (descriptor->handle_alignment - 1U))
        << descriptor->name;
    EXPECT_NE(0U, descriptor->scratch_alignment) << descriptor->name;
    EXPECT_EQ(0U, descriptor->scratch_alignment &
                      (descriptor->scratch_alignment - 1U))
        << descriptor->name;
  }
}

TEST(BackendDescriptor, ScalarQueryReflectsTheKernelRegistry) {
  const infr_backend_descriptor *scalar =
      infr_backend_descriptor_find("scalar");
  ASSERT_NE(nullptr, scalar);
  ASSERT_EQ(INFR_OK, infr_kernel_init());

  infr_backend_query query = query_of("relu", INFR_DTYPE_F32, INFR_QUANT_NONE,
                                      nullptr, INFR_BACKEND_LAYOUT_ANY);
  EXPECT_EQ(INFR_OK, infr_backend_descriptor_query(scalar, &query));

  query.op = "no_such_operator";
  EXPECT_EQ(INFR_ERR_UNSUPPORTED,
            infr_backend_descriptor_query(scalar, &query));

  query.op = nullptr;
  EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
            infr_backend_descriptor_query(scalar, &query));
  query.op = "relu";

  infr_shape bad_shape{};
  bad_shape.rank = INFR_TENSOR_MAX_RANK + 1U;
  query.shape = &bad_shape;
  EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
            infr_backend_descriptor_query(scalar, &query));
}

TEST(BackendDescriptor, VendorQueriesHonorTheBuildConfiguration) {
  const infr_backend_descriptor *cmsis =
      infr_backend_descriptor_find("cmsis_nn");
  const infr_backend_descriptor *xnnpack =
      infr_backend_descriptor_find("xnnpack");
  ASSERT_NE(nullptr, cmsis);
  ASSERT_NE(nullptr, xnnpack);

  const int cmsis_on = infr_backend_present() != 0;
  const int xnnpack_on = infr_backend_conv2d_f32_present() != 0;
  const infr_shape rank4 = shape_of(4U);
  const infr_shape rank2 = shape_of(2U);
  const infr_shape rank1 = shape_of(1U);

  infr_backend_query cmsis_conv = query_of(
      "conv2d", INFR_DTYPE_I8, INFR_QUANT_PER_TENSOR, &rank4,
      INFR_BACKEND_LAYOUT_NHWC);
  EXPECT_EQ(cmsis_on ? INFR_OK : INFR_ERR_NOT_IMPLEMENTED,
            infr_backend_descriptor_query(cmsis, &cmsis_conv));

  infr_backend_query cmsis_fc = query_of(
      "fc", INFR_DTYPE_I8, INFR_QUANT_PER_TENSOR, &rank2,
      INFR_BACKEND_LAYOUT_ROW_MAJOR);
  EXPECT_EQ(cmsis_on ? INFR_OK : INFR_ERR_NOT_IMPLEMENTED,
            infr_backend_descriptor_query(cmsis, &cmsis_fc));

  infr_backend_query xnn_conv = query_of(
      "conv2d", INFR_DTYPE_F32, INFR_QUANT_NONE, &rank4,
      INFR_BACKEND_LAYOUT_NHWC);
  EXPECT_EQ(xnnpack_on ? INFR_OK : INFR_ERR_NOT_IMPLEMENTED,
            infr_backend_descriptor_query(xnnpack, &xnn_conv));

  infr_backend_query xnn_fc = query_of(
      "fc", INFR_DTYPE_I8, INFR_QUANT_PER_TENSOR, &rank2,
      INFR_BACKEND_LAYOUT_ROW_MAJOR);
  EXPECT_EQ(xnnpack_on ? INFR_OK : INFR_ERR_NOT_IMPLEMENTED,
            infr_backend_descriptor_query(xnnpack, &xnn_fc));

  /* A declared backend still refuses a rank/layout it does not implement, and
   * an undeclared cell is `UNSUPPORTED` rather than a silent YES.
   *
   * 已声明的后端仍拒绝它不实现的秩/布局；未声明的格答 `UNSUPPORTED`，而不是
   * 静默的 YES。 */
  if (cmsis_on) {
    infr_backend_query mismatch = query_of(
        "conv2d", INFR_DTYPE_I8, INFR_QUANT_PER_TENSOR, &rank2,
        INFR_BACKEND_LAYOUT_NHWC);
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_backend_descriptor_query(cmsis, &mismatch));
    infr_backend_query absent = query_of(
        "conv2d", INFR_DTYPE_F32, INFR_QUANT_NONE, &rank4,
        INFR_BACKEND_LAYOUT_NHWC);
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_backend_descriptor_query(cmsis, &absent));
    infr_backend_query f32_fc = query_of(
        "fc", INFR_DTYPE_F32, INFR_QUANT_NONE, &rank1,
        INFR_BACKEND_LAYOUT_ROW_MAJOR);
    const bool f32_compiled =
        (cmsis->feature_flags & INFR_BACKEND_FEATURE_F32) != 0U;
    EXPECT_EQ(f32_compiled ? INFR_OK : INFR_ERR_NOT_IMPLEMENTED,
              infr_backend_descriptor_query(cmsis, &f32_fc));
  }
  if (xnnpack_on) {
    infr_backend_query mismatch = query_of(
        "conv2d", INFR_DTYPE_F32, INFR_QUANT_NONE, &rank2,
        INFR_BACKEND_LAYOUT_NHWC);
    EXPECT_EQ(INFR_ERR_UNSUPPORTED,
              infr_backend_descriptor_query(xnnpack, &mismatch));
  }
}

TEST(BackendDescriptor, VendorLifecyclePreparesRunsReleasesFcInt8) {
  for (const char *name : {"cmsis_nn", "xnnpack"}) {
    const infr_backend_descriptor *descriptor =
        infr_backend_descriptor_find(name);
    ASSERT_NE(nullptr, descriptor);
    ASSERT_NE(nullptr, descriptor->prepare) << name;
    ASSERT_NE(nullptr, descriptor->run) << name;
    ASSERT_NE(nullptr, descriptor->release) << name;
    EXPECT_GT(descriptor->handle_bytes, 0U) << name;

    infr_shape shape{};
    shape.rank = 2U;
    shape.dims[0] = 2U; /* out_c */
    shape.dims[1] = 3U; /* terms */
    infr_quant quant{};
    quant.kind = INFR_QUANT_PER_TENSOR;
    quant.scale = 0.5F;
    quant.requant_multiplier_q31 = 1073741824; /* 0.5 in Q0.31 */
    quant.requant_shift = -1;
    quant.zero_point = 0;
    infr_backend_query query = query_of(
        "fc", INFR_DTYPE_I8, INFR_QUANT_PER_TENSOR, &shape,
        INFR_BACKEND_LAYOUT_ROW_MAJOR);
    query.quant_params = &quant;

    std::vector<std::uint64_t> storage(
        (descriptor->handle_bytes + 7U) / 8U, 0U);
    const infr_status queried =
        infr_backend_descriptor_query(descriptor, &query);
    if (queried == INFR_ERR_NOT_IMPLEMENTED) {
      EXPECT_EQ(INFR_ERR_NOT_IMPLEMENTED,
                descriptor->prepare(descriptor, &query, storage.data(),
                                    descriptor->handle_bytes));
      continue;
    }
    ASSERT_EQ(INFR_OK, queried) << name;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              descriptor->prepare(descriptor, &query, storage.data(),
                                  descriptor->handle_bytes - 1U));

    std::vector<std::int8_t> x = {1, 2, 3};
    std::vector<std::int8_t> filter = {1, 0, 0, 0, 1, 0};
    std::vector<std::int32_t> bias = {0, 1};
    std::vector<std::int8_t> output(2U, 0);
    std::vector<std::uint8_t> scratch(32U, 0U);
    const void *inputs[3] = {x.data(), filter.data(), bias.data()};
    void *outputs[1] = {output.data()};
    infr_backend_call call{};
    call.inputs = inputs;
    call.input_count = 3U;
    call.outputs = outputs;
    call.output_count = 1U;
    call.scratch = scratch.data();
    call.scratch_bytes = static_cast<std::uint32_t>(scratch.size());

    ASSERT_EQ(INFR_OK, descriptor->prepare(descriptor, &query, storage.data(),
                                           descriptor->handle_bytes));
    ASSERT_EQ(INFR_OK, descriptor->run(descriptor, storage.data(), &call));

    std::vector<std::int8_t> expected(2U, 0);
    std::vector<std::uint8_t> direct_scratch(32U, 0U);
    infr_backend_fc_i8_args direct{};
    direct.input = x.data();
    direct.filter = filter.data();
    direct.bias = bias.data();
    direct.output = expected.data();
    direct.terms = 3U;
    direct.out_c = 2U;
    direct.multiplier_q31 = quant.requant_multiplier_q31;
    direct.shift = quant.requant_shift;
    direct.output_zero_point = quant.zero_point;
    direct.scratch = direct_scratch.data();
    direct.scratch_bytes = static_cast<std::uint32_t>(direct_scratch.size());
    ASSERT_EQ(INFR_OK, infr_backend_fc_i8(&direct));
    EXPECT_EQ(expected, output) << name;

    descriptor->release(descriptor, storage.data());
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT,
              descriptor->run(descriptor, storage.data(), &call));
  }
}

TEST(BackendDescriptor, PlatformQueryReportsCompileFacts) {
  infr_backend_platform_info info{};
  ASSERT_EQ(INFR_OK, infr_backend_platform_query(&info));
  EXPECT_EQ(static_cast<std::uint32_t>(sizeof(infr_backend_platform_info)),
            info.struct_size);
  EXPECT_EQ(INFR_BACKEND_DESCRIPTOR_VERSION, info.version);
  EXPECT_EQ(infr_backend_descriptor_count(), info.backend_count);

#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
  EXPECT_NE(0U, info.platform_mask & INFR_BACKEND_PLATFORM_X86);
#elif defined(__arm__) || defined(__aarch64__) || defined(_M_ARM) || defined(_M_ARM64)
  EXPECT_NE(0U, info.platform_mask & INFR_BACKEND_PLATFORM_ARM);
#elif defined(__riscv)
  EXPECT_NE(0U, info.platform_mask & INFR_BACKEND_PLATFORM_RISCV);
#endif
#if defined(__riscv_vector)
  EXPECT_NE(0U, info.feature_flags & INFR_BACKEND_FEATURE_RVV);
#else
  EXPECT_EQ(0U, info.feature_flags & INFR_BACKEND_FEATURE_RVV);
  EXPECT_EQ(0U, info.vlen_bits);
#endif
  EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_backend_platform_query(nullptr));
}
