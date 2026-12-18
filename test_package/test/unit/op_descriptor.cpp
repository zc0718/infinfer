// Conan::ImportStart
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <string>

#include <infinfer/infinfer.h>
// Conan::ImportEnd

/*
 * H-02 op/attribute descriptor queries are generated from the same L0 manifest
 * as the blob writer and reader. These tests pin the public C ABI facts and
 * the cross-check that every operator attribute is declared in one schema.
 *
 * H-02 的算子/属性描述符查询与 blob 写读器共用同一份 L0 manifest。下面的用例
 * 钉住公开 C ABI 的事实，并交叉检查每个算子引用的属性都在同一份 schema 中声明。
 */

namespace {

bool contains_token(const char* list, const char* token) {
    if (list == nullptr || token == nullptr) {
        return false;
    }
    const std::size_t token_len = std::strlen(token);
    const char* at = list;
    while (*at != '\0') {
        const char* comma = std::strchr(at, ',');
        const std::size_t len = comma == nullptr ? std::strlen(at)
                                                 : static_cast<std::size_t>(comma - at);
        if (len == token_len && std::memcmp(at, token, token_len) == 0) {
            return true;
        }
        if (comma == nullptr) {
            break;
        }
        at = comma + 1;
    }
    return false;
}

} // namespace

TEST(OpDescriptor, GeneratedDescriptorCoversOperatorsAndMatrixLinks) {
    EXPECT_EQ(37U, infr_op_count());

    const infr_op_descriptor* conv = infr_op_get_info(1U);
    ASSERT_NE(nullptr, conv);
    EXPECT_EQ(sizeof(infr_op_descriptor), conv->struct_size);
    EXPECT_EQ(1U, conv->version);
    EXPECT_EQ(1U, conv->code);
    EXPECT_STREQ("conv2d", conv->name);
    EXPECT_STREQ("conv2d", conv->handler);
    EXPECT_STREQ("direct", conv->lowering);
    EXPECT_EQ(2U, conv->arity_min);
    EXPECT_EQ(3U, conv->arity);
    EXPECT_EQ(1U, conv->outputs);
    EXPECT_EQ(INFR_OP_DESCRIPTOR_FLAG_ACCEPTS_ACTIVATION, conv->flags);
    EXPECT_STREQ("input,filter,bias", conv->roles);
    EXPECT_STREQ("stride,pad,groups,dilation", conv->attrs);
    EXPECT_STREQ("nhwc", conv->layout);
    EXPECT_STREQ("conv2d", conv->backend);
    EXPECT_STREQ("conv2d", conv->matrix);
    EXPECT_TRUE(contains_token(conv->dtype_quant, "fp32/none"));
    EXPECT_TRUE(contains_token(conv->onnx, "Conv"));
    EXPECT_TRUE(contains_token(conv->tflite, "CONV_2D"));
    EXPECT_STREQ("done", conv->grad);
    EXPECT_NE(nullptr, std::strstr(conv->tests, "hello_i8"));

    const infr_op_descriptor* alias = infr_op_get_info_by_name("mean_hw");
    ASSERT_NE(nullptr, alias);
    EXPECT_STREQ("mean", alias->handler);
    EXPECT_STREQ("alias:mean", alias->lowering);
    EXPECT_EQ(alias, infr_op_get_info(3U));
    EXPECT_EQ(infr_op_get_info(0U), infr_op_get_info_by_name("input"));
    EXPECT_EQ(nullptr, infr_op_get_info(255U));
    EXPECT_EQ(nullptr, infr_op_get_info_by_name("not_an_operator"));
    EXPECT_EQ(nullptr, infr_op_get_info_by_name(nullptr));
}

TEST(OpDescriptor, AttributeSchemaCarriesTypesDefaultsAndValues) {
    EXPECT_EQ(39U, infr_attr_count());

    const infr_attr_descriptor* stride = infr_attr_get_info("stride");
    ASSERT_NE(nullptr, stride);
    EXPECT_EQ(sizeof(infr_attr_descriptor), stride->struct_size);
    EXPECT_EQ(1U, stride->version);
    EXPECT_EQ(INFR_ATTR_U32X2, stride->type);
    EXPECT_EQ(0U, stride->flags);
    EXPECT_STREQ("1,1", stride->default_value);
    EXPECT_STREQ("", stride->values);

    const infr_attr_descriptor* axis = infr_attr_get_info("axis");
    ASSERT_NE(nullptr, axis);
    EXPECT_EQ(INFR_ATTR_U32, axis->type);
    EXPECT_EQ(INFR_ATTR_FLAG_REQUIRED, axis->flags);
    EXPECT_STREQ("", axis->default_value);

    const infr_attr_descriptor* act = infr_attr_get_info("act");
    ASSERT_NE(nullptr, act);
    EXPECT_EQ(INFR_ATTR_ACTIVATION, act->type);
    EXPECT_STREQ("none", act->default_value);
    EXPECT_TRUE(contains_token(act->values, "relu"));
    EXPECT_TRUE(contains_token(act->values, "sigmoid"));

    const infr_attr_descriptor* mode = infr_attr_get_info("mode");
    ASSERT_NE(nullptr, mode);
    EXPECT_EQ(INFR_ATTR_ENUM, mode->type);
    EXPECT_EQ(INFR_ATTR_FLAG_REQUIRED, mode->flags);
    EXPECT_STREQ("nearest,bilinear", mode->values);

    const infr_attr_descriptor* causal = infr_attr_get_info("causal");
    ASSERT_NE(nullptr, causal);
    EXPECT_EQ(INFR_ATTR_BOOL, causal->type);
    EXPECT_STREQ("false", causal->default_value);

    EXPECT_EQ(infr_attr_get_info_at(0U), infr_attr_get_info("act"));
    EXPECT_EQ(nullptr, infr_attr_get_info_at(39U));
    EXPECT_EQ(nullptr, infr_attr_get_info("not_an_attribute"));
    EXPECT_EQ(nullptr, infr_attr_get_info(nullptr));
}

TEST(OpDescriptor, EveryReferencedAttributeIsDeclared) {
    for (std::uint32_t code = 0U; code < infr_op_count(); ++code) {
        const infr_op_descriptor* op = infr_op_get_info(code);
        ASSERT_NE(nullptr, op);
        const char* at = op->attrs;
        while (*at != '\0') {
            const char* comma = std::strchr(at, ',');
            const std::size_t len = comma == nullptr ? std::strlen(at)
                                                     : static_cast<std::size_t>(comma - at);
            const std::string name(at, len);
            EXPECT_NE(nullptr, infr_attr_get_info(name.c_str()))
                << "op " << op->name << " references undeclared attribute " << name;
            if (comma == nullptr) {
                break;
            }
            at = comma + 1;
        }
    }
}
