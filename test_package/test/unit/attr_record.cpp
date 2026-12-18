// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>

#include <infinfer/runtime/graph_exec.h>
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file attr_record.cpp
 * @brief [en] H-02.3 typed operator attributes: bounded validation against generated schema.
 * @brief [zh] H-02.3 类型化算子属性：按生成 schema 做有界校验。
 * @note [en] The cases pin the generic attribute record contract independently
 *            of any built-in operator branch: known numeric/string values pass,
 *            while unknown, undeclared, duplicate, mistyped, oversized,
 *            unterminated and missing-required attributes return named
 *            failures without allocating memory.
 * @note [zh] 这些用例独立于内置算子分支钉住通用属性记录契约：已知数值/字符串值通过，
 *            未知、未声明、重复、类型错误、尺寸错误、无终止符与缺失必需属性返回具名失败，
 *            且整个校验不分配内存。
 * @since 0.1.0
 */

namespace {

infr_attr_record make_record(const char* name, infr_attr_type type, uint32_t element_count, const void* data,
                             uint32_t data_bytes) {
    infr_attr_record record{};
    record.struct_size = sizeof(record);
    record.version = INFR_ATTR_RECORD_VERSION;
    record.name = name;
    record.type = type;
    record.element_count = element_count;
    record.data = data;
    record.data_bytes = data_bytes;
    return record;
}

infr_op_attrs make_attrs(const infr_attr_record* records, uint32_t count) {
    infr_op_attrs attrs{};
    attrs.struct_size = sizeof(attrs);
    attrs.version = INFR_OP_ATTRS_VERSION;
    attrs.records = records;
    attrs.record_count = count;
    return attrs;
}

} // namespace

/**
 * @brief [en] A required U32 and optional U32X2 value validate; absent required fails.
 * @brief [zh] 必需 U32 与可选 U32X2 值通过校验；缺失必需属性失败。
 * @since 0.1.0
 */
TEST(TypedAttributes, ValidatesRequiredAndOptionalNumericValues) {
    uint32_t axis = 1U;
    infr_attr_record axis_record = make_record("axis", INFR_ATTR_U32, 1U, &axis, static_cast<uint32_t>(sizeof(axis)));
    infr_op_attrs attrs = make_attrs(&axis_record, 1U);
    const char* why = "sentinel";
    EXPECT_EQ(INFR_OK, infr_op_attrs_validate("softmax", &attrs, &why));
    EXPECT_EQ(nullptr, why);

    why = "sentinel";
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_op_attrs_validate("softmax", nullptr, &why));
    ASSERT_NE(nullptr, why);
    EXPECT_STREQ("required attribute is missing", why);

    uint32_t stride[2] = {2U, 3U};
    infr_attr_record stride_record =
        make_record("stride", INFR_ATTR_U32X2, 2U, stride, static_cast<uint32_t>(sizeof(stride)));
    infr_op_attrs optional = make_attrs(&stride_record, 1U);
    EXPECT_EQ(INFR_OK, infr_op_attrs_validate("conv2d", &optional, nullptr));
    EXPECT_EQ(INFR_OK, infr_op_attrs_validate("conv2d", nullptr, nullptr));
}

/**
 * @brief [en] Type, size and duplicate mismatches are rejected with named reasons.
 * @brief [zh] 类型、尺寸与重复不匹配以具名理由拒绝。
 * @since 0.1.0
 */
TEST(TypedAttributes, RejectsMalformedAndMismatchedRecords) {
    uint32_t axis = 1U;
    infr_attr_record wrong_type = make_record("axis", INFR_ATTR_F32, 1U, &axis, static_cast<uint32_t>(sizeof(axis)));
    infr_op_attrs wrong_type_attrs = make_attrs(&wrong_type, 1U);
    const char* why = nullptr;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_op_attrs_validate("softmax", &wrong_type_attrs, &why));
    ASSERT_NE(nullptr, why);
    EXPECT_STREQ("attribute type mismatch", why);

    infr_attr_record short_payload =
        make_record("axis", INFR_ATTR_U32, 1U, &axis, static_cast<uint32_t>(sizeof(axis) - 1U));
    infr_op_attrs short_attrs = make_attrs(&short_payload, 1U);
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_op_attrs_validate("softmax", &short_attrs, &why));
    ASSERT_NE(nullptr, why);
    EXPECT_STREQ("attribute payload size mismatch", why);

    infr_attr_record duplicate[2] = {make_record("axis", INFR_ATTR_U32, 1U, &axis, 4U),
                                     make_record("axis", INFR_ATTR_U32, 1U, &axis, 4U)};
    infr_op_attrs duplicate_attrs = make_attrs(duplicate, 2U);
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_op_attrs_validate("softmax", &duplicate_attrs, &why));
    ASSERT_NE(nullptr, why);
    EXPECT_STREQ("duplicate attribute", why);

    infr_attr_record malformed = make_record("axis", INFR_ATTR_U32, 1U, &axis, 4U);
    malformed.version = 0U;
    infr_op_attrs malformed_attrs = make_attrs(&malformed, 1U);
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_op_attrs_validate("softmax", &malformed_attrs, &why));
    ASSERT_NE(nullptr, why);
    EXPECT_STREQ("malformed attribute record", why);

    infr_op_attrs malformed_set = make_attrs(nullptr, 0U);
    malformed_set.version = 0U;
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_op_attrs_validate("conv2d", &malformed_set, &why));
    ASSERT_NE(nullptr, why);
    EXPECT_STREQ("malformed attribute set", why);
}

/**
 * @brief [en] Unknown/undeclared names and bad enum/activation strings are refused.
 * @brief [zh] 未知/未声明名字与非法的 enum/activation 字符串被拒绝。
 * @since 0.1.0
 */
TEST(TypedAttributes, RejectsUnknownNamesAndInvalidText) {
    uint32_t axis = 1U;
    infr_attr_record unknown = make_record("no_such_attr", INFR_ATTR_U32, 1U, &axis, 4U);
    infr_op_attrs unknown_attrs = make_attrs(&unknown, 1U);
    const char* why = nullptr;
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_op_attrs_validate("conv2d", &unknown_attrs, &why));
    ASSERT_NE(nullptr, why);
    EXPECT_STREQ("unknown attribute", why);

    infr_attr_record undeclared = make_record("axis", INFR_ATTR_U32, 1U, &axis, 4U);
    infr_op_attrs undeclared_attrs = make_attrs(&undeclared, 1U);
    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_op_attrs_validate("conv2d", &undeclared_attrs, &why));
    ASSERT_NE(nullptr, why);
    EXPECT_STREQ("attribute is not declared by this operator", why);

    static const char nearest[] = "nearest";
    static const char bad_mode[] = "cubic";
    int64_t out_dims[4] = {-1, 0, 0, 0};
    infr_attr_record good_mode =
        make_record("mode", INFR_ATTR_ENUM, 1U, nearest, static_cast<uint32_t>(sizeof(nearest)));
    infr_attr_record out_dims_record =
        make_record("out_dims", INFR_ATTR_I64X4, 4U, out_dims, static_cast<uint32_t>(sizeof(out_dims)));
    infr_attr_record resize_records[2] = {good_mode, out_dims_record};
    infr_op_attrs resize_attrs = make_attrs(resize_records, 2U);
    EXPECT_EQ(INFR_OK, infr_op_attrs_validate("resize", &resize_attrs, &why));
    EXPECT_EQ(nullptr, why);

    infr_attr_record bad_mode_record =
        make_record("mode", INFR_ATTR_ENUM, 1U, bad_mode, static_cast<uint32_t>(sizeof(bad_mode)));
    infr_attr_record bad_resize_records[2] = {bad_mode_record, out_dims_record};
    infr_op_attrs bad_resize_attrs = make_attrs(bad_resize_records, 2U);
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_op_attrs_validate("resize", &bad_resize_attrs, &why));
    ASSERT_NE(nullptr, why);
    EXPECT_STREQ("attribute value is not allowed by the schema", why);

    static const char relu[] = "relu";
    infr_attr_record activation_record =
        make_record("act", INFR_ATTR_ACTIVATION, 1U, relu, static_cast<uint32_t>(sizeof(relu)));
    infr_op_attrs activation_attrs = make_attrs(&activation_record, 1U);
    EXPECT_EQ(INFR_OK, infr_op_attrs_validate("activation", &activation_attrs, &why));

    char unterminated[3] = {'a', 'b', 'c'};
    infr_attr_record bad_text =
        make_record("act", INFR_ATTR_ACTIVATION, 1U, unterminated, static_cast<uint32_t>(sizeof(unterminated)));
    infr_op_attrs bad_text_attrs = make_attrs(&bad_text, 1U);
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_op_attrs_validate("activation", &bad_text_attrs, &why));
    ASSERT_NE(nullptr, why);
    EXPECT_STREQ("attribute text is missing a bounded NUL terminator", why);

    EXPECT_EQ(INFR_ERR_UNSUPPORTED, infr_op_attrs_validate("no_such_op", nullptr, &why));
    ASSERT_NE(nullptr, why);
    EXPECT_STREQ("unknown operator", why);
    EXPECT_EQ(INFR_ERR_INVALID_ARGUMENT, infr_op_attrs_validate(nullptr, nullptr, &why));
    ASSERT_NE(nullptr, why);
    EXPECT_STREQ("operator name is null", why);
}
