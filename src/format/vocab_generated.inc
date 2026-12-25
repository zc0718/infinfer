// Generated from src/spec/vocab.yml by .github/project/vocab_gen.py.
// manifest-sha256: d0512cd0ebb96936e29f88f34da71390c1ce7d7bdee9fe715e0d834839f8a7fa
// Do not edit by hand; run `.github/project/vocab_gen.py --write` after changing the manifest.

struct DtypeRow {
    uint32_t stored;
    uint32_t width;
    infr_dtype mapped;
};

constexpr DtypeRow kDtypes[] = {
    {1U, 4U, INFR_DTYPE_F32},
    {2U, 1U, INFR_DTYPE_I8},
    {3U, 4U, INFR_DTYPE_I32},
    {4U, 2U, INFR_DTYPE_F16},
    {5U, 2U, INFR_DTYPE_BF16},
};

constexpr uint32_t kDtypeCount = sizeof(kDtypes) / sizeof(kDtypes[0]);
constexpr uint32_t kDtypeCountV6 = 3U;

struct QuantRow {
    uint8_t code;
    infr_quant_kind mapped;
};

constexpr QuantRow kQuantRows[] = {
    {0U, INFR_QUANT_NONE},
    {1U, INFR_QUANT_PER_TENSOR},
    {2U, INFR_QUANT_PER_CHANNEL},
    {3U, INFR_QUANT_PER_GROUP},
};

constexpr uint32_t kQuantCount = sizeof(kQuantRows) / sizeof(kQuantRows[0]);

struct OpRow {
    uint8_t code;
    const char* name;
    const char* handler;
    const char* lowering;
    uint8_t arity_min;
    uint8_t arity;
    uint8_t outputs;
    uint8_t accepts_activation;
    const char* roles;
    const char* attrs;
    const char* layout;
    const char* backend;
    const char* matrix;
    const char* dtype_quant;
    const char* onnx;
    const char* tflite;
    const char* grad;
    const char* tests;
};

constexpr OpRow kOps[] = {
    {0U, "input", "input", "declaration", 0U, 0U, 1U, 0U, "", "", "any", "input", "", "", "", "", "none", ""},
    {1U, "conv2d", "conv2d", "direct", 2U, 3U, 1U, 1U, "input,filter,bias", "stride,pad,groups,dilation", "nhwc", "conv2d", "conv2d", "fp32/none,fp16/none,int8/tensor", "Conv", "CONV_2D", "done", "ComposedGrad/DenseConvIsDifferentiableInAllThreePartials,graph_kat_k2_conv_micro,hello_i8,k2m_mobilenet,k7_adapt,mbv3-real-model-numerics,micro-speech-real-model,on-device-adaptation,resnet-block-numerics"},
    {2U, "max_pool2d", "max_pool2d", "direct", 1U, 1U, 1U, 1U, "input", "kernel,stride,pad", "nhwc", "max_pool2d", "max_pool2d", "fp32/none,int8/none,fp16/none", "MaxPool", "MAX_POOL_2D", "no-grad", "graph_kat_k2_conv_micro,speech-block-numerics"},
    {3U, "mean_hw", "mean", "alias:mean", 1U, 1U, 1U, 1U, "input", "", "any", "mean", "mean", "fp32/none,fp16/none,int8/tensor", "ReduceMean", "MEAN", "done", "ComposedGrad/MeanIsDifferentiableAsSumThenScale,ComposedGrad/MeanNodeIsDifferentiableAsAUniformBroadcast,graph_kat_k2_conv_micro,k2m_mobilenet,k7_adapt,mbv3-real-model-numerics,on-device-adaptation"},
    {4U, "fc", "fc", "direct", 2U, 3U, 1U, 1U, "input,weight,bias", "", "row_major", "fc", "fc", "fp32/none,int8/tensor,int16/tensor,fp16/none", "Gemm,MatMul", "FULLY_CONNECTED", "done", "GradMlp/WeightsMatchDifference,decoder-executor-parity,hello_i8,k2m_mobilenet,k7_adapt,mbv3-real-model-numerics,micro-speech-real-model,on-device-adaptation,test_package/test/unit/graph_blob_minimind_executor.cpp::GraphBlobMinimindExecutor.MatchesTheInterpreterBitForBit"},
    {5U, "mul", "mul", "direct", 2U, 2U, 1U, 1U, "lhs,rhs", "form", "any", "mul", "mul", "fp32/none,int8/tensor,fp16/none", "Mul", "MUL", "done", "GradMul/MatchesCentralDifference,k2m_mobilenet,k7_adapt,mbv3-real-model-numerics,on-device-adaptation"},
    {6U, "add", "add", "direct", 2U, 2U, 1U, 1U, "lhs,rhs", "form", "any", "add", "add", "fp32/none,int8/tensor,fp16/none", "Add", "ADD", "done", "GradAdd/MatchesCentralDifference,k2m_mobilenet,k7_adapt,mbv3-real-model-numerics,on-device-adaptation"},
    {7U, "slice", "slice", "direct", 1U, 1U, 1U, 1U, "input", "axis,start,end,step", "any", "slice", "slice", "fp32/none,int8/none,fp16/none", "Slice", "SLICE,STRIDED_SLICE", "done", "ComposedGrad/SliceIsDifferentiableAsAScatterIntoItsWindow,k4_slice"},
    {8U, "transpose", "transpose", "direct", 1U, 1U, 1U, 1U, "input", "rank,perm", "any", "transpose", "transpose", "fp32/none,int8/none,fp16/none", "Transpose", "TRANSPOSE", "done", "ComposedGrad/TransposeIsDifferentiableAsTheInversePermutation,k5_composed"},
    {9U, "concat", "concat", "direct", 2U, 8U, 1U, 1U, "inputs", "axis", "any", "concat", "concat", "fp32/none,int8/none,fp16/none", "Concat", "CONCATENATION", "no-grad", "k5_composed"},
    {10U, "resize", "resize", "direct", 1U, 1U, 1U, 1U, "input", "mode,out_dims", "nhwc", "resize", "resize", "fp32/none,int8/none,fp16/none", "Resize", "RESIZE_NEAREST_NEIGHBOR", "no-grad", "k5_composed,segmentation-block-numerics"},
    {11U, "softmax", "softmax", "direct", 1U, 1U, 1U, 1U, "input", "axis", "any", "softmax", "softmax", "fp32/none,int8/tensor,fp16/none", "Softmax", "SOFTMAX", "done", "ComposedGrad/SoftmaxIsDifferentiableAsExpSumRsqrtMulScale,decoder-executor-parity,hello_i8,k5_composed,micro-speech-real-model,test_package/test/unit/graph_blob_minimind_executor.cpp::GraphBlobMinimindExecutor.MatchesTheInterpreterBitForBit"},
    {12U, "layer_norm", "layer_norm", "direct", 2U, 3U, 1U, 1U, "input,scale,bias", "axis,epsilon", "row_major", "layer_norm", "layer_norm", "fp32/none,int8/tensor,fp16/none", "LayerNormalization", "", "done", "ComposedGrad/LayerNormIsDifferentiableAsItsOwnArithmetic,k5_composed"},
    {13U, "lstm", "lstm", "declined", 5U, 7U, 2U, 0U, "x,h,c,w,r,b,p", "hidden,dirs,clip", "row_major", "lstm", "lstm", "fp32/none", "LSTM", "", "no-grad", "k6_lstm"},
    {14U, "sub", "sub", "direct", 2U, 2U, 1U, 1U, "lhs,rhs", "form", "any", "sub", "sub", "fp32/none,int8/tensor,fp16/none", "Sub", "SUB", "done", "GradSub/MatchesCentralDifference"},
    {15U, "maximum", "maximum", "direct", 2U, 2U, 1U, 1U, "lhs,rhs", "form", "any", "maximum", "maximum", "fp32/none,fp16/none", "Max", "MAXIMUM", "done", "GradMaximum/MatchesCentralDifference"},
    {16U, "minimum", "minimum", "direct", 2U, 2U, 1U, 1U, "lhs,rhs", "form", "any", "minimum", "minimum", "fp32/none,int8/none,fp16/none", "Min", "MINIMUM", "done", "GradMinimum/MatchesCentralDifference"},
    {17U, "div", "div", "direct", 2U, 2U, 1U, 1U, "lhs,rhs", "form", "any", "div", "div", "fp32/none,fp16/none", "Div", "DIV", "done", "GradDiv/MatchesCentralDifference"},
    {18U, "pad", "pad", "direct", 1U, 1U, 1U, 1U, "input", "pads", "any", "pad", "pad", "fp32/none,int8/tensor,fp16/none", "Pad", "PAD,PADV2", "done", "ComposedGrad/PadIsDifferentiableAsACropOfDy,GraphPad/MatchesAnIndependentReference"},
    {19U, "lstm_fused", "lstm_fused", "direct", 15U, 15U, 1U, 1U, "x,h,c,weights", "timesteps,input_size,hidden_size", "row_major", "lstm_fused", "lstm_fused", "fp32/none,fp16/none", "", "UNIDIRECTIONAL_SEQUENCE_LSTM", "no-grad", "sequence-lstm-real,test_package/test/unit/graph_blob_lstm_real.cpp::GraphBlobLstmReal.RunsATranslatedModelThroughFourOperators"},
    {20U, "transpose_conv", "transpose_conv", "direct", 2U, 3U, 1U, 1U, "input,filter,bias", "kernel,stride,pad", "nhwc", "transpose_conv", "transpose_conv", "fp32/none,fp16/none,int8/tensor", "ConvTranspose", "TRANSPOSE_CONV", "no-grad", ""},
    {21U, "svdf", "svdf", "direct", 4U, 5U, 1U, 1U, "input,feature,time,bias,state", "num_filters,num_units,memory_size", "row_major", "svdf", "svdf", "fp32/none", "", "SVDF", "no-grad", ""},
    {22U, "embedding", "embedding", "direct", 2U, 2U, 1U, 1U, "table,indices", "tokens", "row_major", "embedding", "embedding", "fp32/none,int8/none,fp16/none", "", "", "done", "ComposedGrad/EmbeddingIsDifferentiableAsAnAccumulatingScatter,decoder-executor-parity,minimind,test_package/test/unit/graph_blob_minimind_executor.cpp::GraphBlobMinimindExecutor.MatchesTheInterpreterBitForBit"},
    {23U, "attention", "attention", "direct", 3U, 3U, 1U, 1U, "query,key,value", "heads,scale,causal", "row_major", "attention", "attention", "fp32/none,int8/tensor,fp16/none", "", "", "done", "ComposedGrad/AttentionIsDifferentiableThroughTheSoftmaxShift,decoder-executor-parity,minimind,test_package/test/unit/graph_blob_minimind_executor.cpp::GraphBlobMinimindExecutor.MatchesTheInterpreterBitForBit"},
    {24U, "attention_cache", "attention_cache", "direct", 5U, 5U, 1U, 1U, "query,key,value,k_cache,v_cache", "heads,position,scale", "row_major", "attention_cache", "attention_cache", "fp32/none,int8/tensor,fp16/none", "", "", "done", "ComposedGrad/AttentionCacheBacksGradientIntoTheKeys,minimind"},
    {25U, "rms_norm", "rms_norm", "direct", 2U, 2U, 1U, 1U, "input,weight", "epsilon", "row_major", "rms_norm", "rms_norm", "fp32/none,int8/tensor,fp16/none", "", "", "done", "ComposedGrad/RmsNormIsDifferentiableAsItsOwnArithmetic,decoder-executor-parity,minimind,test_package/test/unit/graph_blob_minimind_executor.cpp::GraphBlobMinimindExecutor.MatchesTheInterpreterBitForBit"},
    {26U, "rope", "rope", "direct", 3U, 3U, 1U, 1U, "input,cos,sin", "positions,start", "row_major", "rope", "rope", "fp32/none,int8/tensor,fp16/none", "", "", "done", "ComposedGrad/RopeIsDifferentiableAsTheTransposedRotation,decoder-executor-parity,minimind,test_package/test/unit/graph_blob_minimind_executor.cpp::GraphBlobMinimindExecutor.MatchesTheInterpreterBitForBit"},
    {27U, "nms", "nms", "declined", 2U, 2U, 2U, 0U, "boxes,scores", "max_output_size,iou_threshold,score_threshold", "any", "nms", "nms", "fp32/none", "", "NON_MAX_SUPPRESSION_V4,NON_MAX_SUPPRESSION_V5", "no-grad", "nms"},
    {28U, "output", "output", "declaration", 1U, 16U, 0U, 0U, "value", "", "any", "output", "", "", "", "", "none", ""},
    {29U, "activation", "activation", "activated", 1U, 1U, 1U, 0U, "input", "act", "any", "activation", "", "", "", "", "none", ""},
    {30U, "quantize", "quantize", "direct", 1U, 1U, 1U, 1U, "input", "", "any", "quantize", "quantize", "fp32/tensor", "QuantizeLinear", "QUANTIZE", "no-grad", ""},
    {31U, "dequantize", "dequantize", "direct", 1U, 1U, 1U, 1U, "input", "", "any", "dequantize", "dequantize", "int8/tensor", "DequantizeLinear", "DEQUANTIZE", "no-grad", ""},
    {32U, "matmul", "matmul", "direct", 2U, 2U, 1U, 1U, "lhs,rhs", "m,k,n,transpose_b", "row_major", "matmul", "matmul", "fp32/none,int8/tensor,fp16/none", "MatMul", "", "done", "GradMatmul/MatchesTheDoubleReferenceInBothTransposeCases,matmul"},
    {33U, "leaky_relu", "leaky_relu", "direct", 2U, 2U, 1U, 1U, "input,alpha", "", "any", "leaky_relu", "leaky_relu", "fp32/none,fp16/none", "LeakyRelu", "LEAKY_RELU", "done", "GradLeakyRelu/MatchesCentralDifference"},
    {34U, "lut", "lut", "direct", 2U, 2U, 1U, 1U, "input,table", "", "any", "lut", "lut", "int8/tensor", "", "", "no-grad", ""},
    {35U, "dequantize_i4", "dequantize_i4", "direct", 2U, 2U, 1U, 1U, "input,group_scales", "", "any", "dequantize_i4", "dequantize_i4", "int8/group", "", "", "no-grad", ""},
    {36U, "split", "split", "direct", 1U, 1U, 2U, 1U, "input", "axis", "any", "split", "split", "fp32/none,int8/none,fp16/none", "Split", "", "no-grad", "detector-neck-numerics"},
    {37U, "stateful_scan", "stateful_scan", "direct", 4U, 4U, 1U, 0U, "x,a,b,s0", "", "any", "stateful_scan", "stateful_scan", "fp32/none", "", "", "no-grad", ""},
    {38U, "sparse_conditional", "sparse_conditional", "direct", 3U, 3U, 1U, 0U, "gate,branch0,branch1", "", "any", "sparse_conditional", "sparse_conditional", "fp32/none", "", "", "no-grad", ""},
    {39U, "gather", "gather", "direct", 2U, 2U, 1U, 0U, "data,index", "", "any", "gather", "gather", "fp32/none", "", "", "no-grad", ""},
};

constexpr uint32_t kOpCount = sizeof(kOps) / sizeof(kOps[0]);
constexpr uint32_t kOpSchemaVersion = 1U;

enum class ActKind : uint8_t {
    kNone = 0U,
    kRelu = 1U,
    kReluN1To1 = 2U,
    kRelu6 = 3U,
    kTanh = 4U,
    kSignBit = 5U,
    kHardSwish = 6U,
    kHardSigmoid = 7U,
    kSilu = 8U,
    kSigmoid = 9U,
};

struct ActRow {
    ActKind kind;
    const char* name;
    bool needs_f32;
};

constexpr ActRow kActRows[] = {
    {ActKind::kNone, "none", false},
    {ActKind::kRelu, "relu", false},
    {ActKind::kReluN1To1, "relu_n1_to_1", true},
    {ActKind::kRelu6, "relu6", true},
    {ActKind::kTanh, "tanh", false},
    {ActKind::kSignBit, "sign_bit", false},
    {ActKind::kHardSwish, "hard_swish", true},
    {ActKind::kHardSigmoid, "hard_sigmoid", true},
    {ActKind::kSilu, "silu", false},
    {ActKind::kSigmoid, "sigmoid", false},
};

constexpr uint32_t kActCount = sizeof(kActRows) / sizeof(kActRows[0]);
