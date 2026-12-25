/* Generated from src/spec/vocab.yml by .github/project/vocab_gen.py. */
/* manifest-sha256: 77b514398a1589c9b0e594544e63129317970571fad190f7230d255a0fc76e4b */
/* Do not edit by hand; run `.github/project/vocab_gen.py --write` after changing the manifest. */

static const infr_dtype_info kDtypeFacts[] = {
    {INFR_DTYPE_F32, 4U, 1U, 1U, 1U, 1U, "f32", "float32", "FLOAT", "FLOAT32", 2U, 3U, 1U, 0U},
    {INFR_DTYPE_I8, 1U, 2U, 0U, 1U, 1U, "i8", "int8", "INT8", "INT8", 3U, 15U, 3U, 9U},
    {INFR_DTYPE_U8, 1U, 0U, 0U, 0U, 0U, "u8", "uint8", "UINT8", "UINT8", 0U, 1U, 2U, 3U},
    {INFR_DTYPE_I16, 2U, 0U, 0U, 1U, 0U, "i16", "int16", "INT16", "INT16", 0U, 2U, 5U, 7U},
    {INFR_DTYPE_I32, 4U, 3U, 0U, 1U, 1U, "i32", "int32", "INT32", "INT32", 3U, 2U, 6U, 2U},
    {INFR_DTYPE_F16, 2U, 4U, 1U, 1U, 1U, "f16", "float16", "FLOAT16", "FLOAT16", 7U, 1U, 10U, 1U},
    {INFR_DTYPE_BF16, 2U, 5U, 1U, 1U, 1U, "bf16", "uint16", "BFLOAT16", "BFLOAT16", 7U, 1U, 16U, 18U},
};

static const infr_quant_kind_info kQuantKindFacts[] = {
    {INFR_QUANT_NONE, 0U, 0U, 0U, 0U, "none"},
    {INFR_QUANT_PER_TENSOR, 1U, 1U, 0U, 0U, "tensor"},
    {INFR_QUANT_PER_CHANNEL, 1U, 1U, 1U, 0U, "channel"},
    {INFR_QUANT_PER_GROUP, 1U, 0U, 0U, 1U, "group"},
};
