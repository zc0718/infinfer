# Generated from src/spec/vocab.yml by .github/project/vocab_gen.py.
# manifest-sha256: d0512cd0ebb96936e29f88f34da71390c1ce7d7bdee9fe715e0d834839f8a7fa
# Do not edit by hand; run `.github/project/vocab_gen.py --write` after changing the manifest.

OP = {
    "input": 0,
    "conv2d": 1,
    "max_pool2d": 2,
    "mean_hw": 3,
    "fc": 4,
    "mul": 5,
    "add": 6,
    "slice": 7,
    "transpose": 8,
    "concat": 9,
    "resize": 10,
    "softmax": 11,
    "layer_norm": 12,
    "lstm": 13,
    "sub": 14,
    "maximum": 15,
    "minimum": 16,
    "div": 17,
    "pad": 18,
    "lstm_fused": 19,
    "transpose_conv": 20,
    "svdf": 21,
    "embedding": 22,
    "attention": 23,
    "attention_cache": 24,
    "rms_norm": 25,
    "rope": 26,
    "nms": 27,
    "output": 28,
    "activation": 29,
    "quantize": 30,
    "dequantize": 31,
    "matmul": 32,
    "leaky_relu": 33,
    "lut": 34,
    "dequantize_i4": 35,
    "split": 36,
    "stateful_scan": 37,
    "sparse_conditional": 38,
    "gather": 39,
}

OP_SCHEMA_VERSION = 1
OP_DESCRIPTORS = {
    "input": {"code": 0, "handler": "input", "lowering": "declaration", "arity_min": 0, "arity": 0, "outputs": 1, "accepts_activation": False, "roles": [], "attrs": [], "layout": "any", "backend": "input", "matrix": None, "dtype_quant": [], "onnx": [], "tflite": [], "grad": "none", "tests": []},
    "conv2d": {"code": 1, "handler": "conv2d", "lowering": "direct", "arity_min": 2, "arity": 3, "outputs": 1, "accepts_activation": True, "roles": ['input', 'filter', 'bias'], "attrs": ['stride', 'pad', 'groups', 'dilation'], "layout": "nhwc", "backend": "conv2d", "matrix": 'conv2d', "dtype_quant": ['fp32/none', 'fp16/none', 'int8/tensor'], "onnx": ['Conv'], "tflite": ['CONV_2D'], "grad": "done", "tests": ['ComposedGrad/DenseConvIsDifferentiableInAllThreePartials', 'graph_kat_k2_conv_micro', 'hello_i8', 'k2m_mobilenet', 'k7_adapt', 'mbv3-real-model-numerics', 'micro-speech-real-model', 'on-device-adaptation', 'resnet-block-numerics']},
    "max_pool2d": {"code": 2, "handler": "max_pool2d", "lowering": "direct", "arity_min": 1, "arity": 1, "outputs": 1, "accepts_activation": True, "roles": ['input'], "attrs": ['kernel', 'stride', 'pad'], "layout": "nhwc", "backend": "max_pool2d", "matrix": 'max_pool2d', "dtype_quant": ['fp32/none', 'int8/none', 'fp16/none'], "onnx": ['MaxPool'], "tflite": ['MAX_POOL_2D'], "grad": "no-grad", "tests": ['graph_kat_k2_conv_micro', 'speech-block-numerics']},
    "mean_hw": {"code": 3, "handler": "mean", "lowering": "alias:mean", "arity_min": 1, "arity": 1, "outputs": 1, "accepts_activation": True, "roles": ['input'], "attrs": [], "layout": "any", "backend": "mean", "matrix": 'mean', "dtype_quant": ['fp32/none', 'fp16/none', 'int8/tensor'], "onnx": ['ReduceMean'], "tflite": ['MEAN'], "grad": "done", "tests": ['ComposedGrad/MeanIsDifferentiableAsSumThenScale', 'ComposedGrad/MeanNodeIsDifferentiableAsAUniformBroadcast', 'graph_kat_k2_conv_micro', 'k2m_mobilenet', 'k7_adapt', 'mbv3-real-model-numerics', 'on-device-adaptation']},
    "fc": {"code": 4, "handler": "fc", "lowering": "direct", "arity_min": 2, "arity": 3, "outputs": 1, "accepts_activation": True, "roles": ['input', 'weight', 'bias'], "attrs": [], "layout": "row_major", "backend": "fc", "matrix": 'fc', "dtype_quant": ['fp32/none', 'int8/tensor', 'int16/tensor', 'fp16/none'], "onnx": ['Gemm', 'MatMul'], "tflite": ['FULLY_CONNECTED'], "grad": "done", "tests": ['GradMlp/WeightsMatchDifference', 'decoder-executor-parity', 'hello_i8', 'k2m_mobilenet', 'k7_adapt', 'mbv3-real-model-numerics', 'micro-speech-real-model', 'on-device-adaptation', 'test_package/test/unit/graph_blob_minimind_executor.cpp::GraphBlobMinimindExecutor.MatchesTheInterpreterBitForBit']},
    "mul": {"code": 5, "handler": "mul", "lowering": "direct", "arity_min": 2, "arity": 2, "outputs": 1, "accepts_activation": True, "roles": ['lhs', 'rhs'], "attrs": ['form'], "layout": "any", "backend": "mul", "matrix": 'mul', "dtype_quant": ['fp32/none', 'int8/tensor', 'fp16/none'], "onnx": ['Mul'], "tflite": ['MUL'], "grad": "done", "tests": ['GradMul/MatchesCentralDifference', 'k2m_mobilenet', 'k7_adapt', 'mbv3-real-model-numerics', 'on-device-adaptation']},
    "add": {"code": 6, "handler": "add", "lowering": "direct", "arity_min": 2, "arity": 2, "outputs": 1, "accepts_activation": True, "roles": ['lhs', 'rhs'], "attrs": ['form'], "layout": "any", "backend": "add", "matrix": 'add', "dtype_quant": ['fp32/none', 'int8/tensor', 'fp16/none'], "onnx": ['Add'], "tflite": ['ADD'], "grad": "done", "tests": ['GradAdd/MatchesCentralDifference', 'k2m_mobilenet', 'k7_adapt', 'mbv3-real-model-numerics', 'on-device-adaptation']},
    "slice": {"code": 7, "handler": "slice", "lowering": "direct", "arity_min": 1, "arity": 1, "outputs": 1, "accepts_activation": True, "roles": ['input'], "attrs": ['axis', 'start', 'end', 'step'], "layout": "any", "backend": "slice", "matrix": 'slice', "dtype_quant": ['fp32/none', 'int8/none', 'fp16/none'], "onnx": ['Slice'], "tflite": ['SLICE', 'STRIDED_SLICE'], "grad": "done", "tests": ['ComposedGrad/SliceIsDifferentiableAsAScatterIntoItsWindow', 'k4_slice']},
    "transpose": {"code": 8, "handler": "transpose", "lowering": "direct", "arity_min": 1, "arity": 1, "outputs": 1, "accepts_activation": True, "roles": ['input'], "attrs": ['rank', 'perm'], "layout": "any", "backend": "transpose", "matrix": 'transpose', "dtype_quant": ['fp32/none', 'int8/none', 'fp16/none'], "onnx": ['Transpose'], "tflite": ['TRANSPOSE'], "grad": "done", "tests": ['ComposedGrad/TransposeIsDifferentiableAsTheInversePermutation', 'k5_composed']},
    "concat": {"code": 9, "handler": "concat", "lowering": "direct", "arity_min": 2, "arity": 8, "outputs": 1, "accepts_activation": True, "roles": ['inputs'], "attrs": ['axis'], "layout": "any", "backend": "concat", "matrix": 'concat', "dtype_quant": ['fp32/none', 'int8/none', 'fp16/none'], "onnx": ['Concat'], "tflite": ['CONCATENATION'], "grad": "no-grad", "tests": ['k5_composed']},
    "resize": {"code": 10, "handler": "resize", "lowering": "direct", "arity_min": 1, "arity": 1, "outputs": 1, "accepts_activation": True, "roles": ['input'], "attrs": ['mode', 'out_dims'], "layout": "nhwc", "backend": "resize", "matrix": 'resize', "dtype_quant": ['fp32/none', 'int8/none', 'fp16/none'], "onnx": ['Resize'], "tflite": ['RESIZE_NEAREST_NEIGHBOR'], "grad": "no-grad", "tests": ['k5_composed', 'segmentation-block-numerics']},
    "softmax": {"code": 11, "handler": "softmax", "lowering": "direct", "arity_min": 1, "arity": 1, "outputs": 1, "accepts_activation": True, "roles": ['input'], "attrs": ['axis'], "layout": "any", "backend": "softmax", "matrix": 'softmax', "dtype_quant": ['fp32/none', 'int8/tensor', 'fp16/none'], "onnx": ['Softmax'], "tflite": ['SOFTMAX'], "grad": "done", "tests": ['ComposedGrad/SoftmaxIsDifferentiableAsExpSumRsqrtMulScale', 'decoder-executor-parity', 'hello_i8', 'k5_composed', 'micro-speech-real-model', 'test_package/test/unit/graph_blob_minimind_executor.cpp::GraphBlobMinimindExecutor.MatchesTheInterpreterBitForBit']},
    "layer_norm": {"code": 12, "handler": "layer_norm", "lowering": "direct", "arity_min": 2, "arity": 3, "outputs": 1, "accepts_activation": True, "roles": ['input', 'scale', 'bias'], "attrs": ['axis', 'epsilon'], "layout": "row_major", "backend": "layer_norm", "matrix": 'layer_norm', "dtype_quant": ['fp32/none', 'int8/tensor', 'fp16/none'], "onnx": ['LayerNormalization'], "tflite": [], "grad": "done", "tests": ['ComposedGrad/LayerNormIsDifferentiableAsItsOwnArithmetic', 'k5_composed']},
    "lstm": {"code": 13, "handler": "lstm", "lowering": "declined", "arity_min": 5, "arity": 7, "outputs": 2, "accepts_activation": False, "roles": ['x', 'h', 'c', 'w', 'r', 'b', 'p'], "attrs": ['hidden', 'dirs', 'clip'], "layout": "row_major", "backend": "lstm", "matrix": 'lstm', "dtype_quant": ['fp32/none'], "onnx": ['LSTM'], "tflite": [], "grad": "no-grad", "tests": ['k6_lstm']},
    "sub": {"code": 14, "handler": "sub", "lowering": "direct", "arity_min": 2, "arity": 2, "outputs": 1, "accepts_activation": True, "roles": ['lhs', 'rhs'], "attrs": ['form'], "layout": "any", "backend": "sub", "matrix": 'sub', "dtype_quant": ['fp32/none', 'int8/tensor', 'fp16/none'], "onnx": ['Sub'], "tflite": ['SUB'], "grad": "done", "tests": ['GradSub/MatchesCentralDifference']},
    "maximum": {"code": 15, "handler": "maximum", "lowering": "direct", "arity_min": 2, "arity": 2, "outputs": 1, "accepts_activation": True, "roles": ['lhs', 'rhs'], "attrs": ['form'], "layout": "any", "backend": "maximum", "matrix": 'maximum', "dtype_quant": ['fp32/none', 'fp16/none'], "onnx": ['Max'], "tflite": ['MAXIMUM'], "grad": "done", "tests": ['GradMaximum/MatchesCentralDifference']},
    "minimum": {"code": 16, "handler": "minimum", "lowering": "direct", "arity_min": 2, "arity": 2, "outputs": 1, "accepts_activation": True, "roles": ['lhs', 'rhs'], "attrs": ['form'], "layout": "any", "backend": "minimum", "matrix": 'minimum', "dtype_quant": ['fp32/none', 'int8/none', 'fp16/none'], "onnx": ['Min'], "tflite": ['MINIMUM'], "grad": "done", "tests": ['GradMinimum/MatchesCentralDifference']},
    "div": {"code": 17, "handler": "div", "lowering": "direct", "arity_min": 2, "arity": 2, "outputs": 1, "accepts_activation": True, "roles": ['lhs', 'rhs'], "attrs": ['form'], "layout": "any", "backend": "div", "matrix": 'div', "dtype_quant": ['fp32/none', 'fp16/none'], "onnx": ['Div'], "tflite": ['DIV'], "grad": "done", "tests": ['GradDiv/MatchesCentralDifference']},
    "pad": {"code": 18, "handler": "pad", "lowering": "direct", "arity_min": 1, "arity": 1, "outputs": 1, "accepts_activation": True, "roles": ['input'], "attrs": ['pads'], "layout": "any", "backend": "pad", "matrix": 'pad', "dtype_quant": ['fp32/none', 'int8/tensor', 'fp16/none'], "onnx": ['Pad'], "tflite": ['PAD', 'PADV2'], "grad": "done", "tests": ['ComposedGrad/PadIsDifferentiableAsACropOfDy', 'GraphPad/MatchesAnIndependentReference']},
    "lstm_fused": {"code": 19, "handler": "lstm_fused", "lowering": "direct", "arity_min": 15, "arity": 15, "outputs": 1, "accepts_activation": True, "roles": ['x', 'h', 'c', 'weights'], "attrs": ['timesteps', 'input_size', 'hidden_size'], "layout": "row_major", "backend": "lstm_fused", "matrix": 'lstm_fused', "dtype_quant": ['fp32/none', 'fp16/none'], "onnx": [], "tflite": ['UNIDIRECTIONAL_SEQUENCE_LSTM'], "grad": "no-grad", "tests": ['sequence-lstm-real', 'test_package/test/unit/graph_blob_lstm_real.cpp::GraphBlobLstmReal.RunsATranslatedModelThroughFourOperators']},
    "transpose_conv": {"code": 20, "handler": "transpose_conv", "lowering": "direct", "arity_min": 2, "arity": 3, "outputs": 1, "accepts_activation": True, "roles": ['input', 'filter', 'bias'], "attrs": ['kernel', 'stride', 'pad'], "layout": "nhwc", "backend": "transpose_conv", "matrix": 'transpose_conv', "dtype_quant": ['fp32/none', 'fp16/none', 'int8/tensor'], "onnx": ['ConvTranspose'], "tflite": ['TRANSPOSE_CONV'], "grad": "no-grad", "tests": []},
    "svdf": {"code": 21, "handler": "svdf", "lowering": "direct", "arity_min": 4, "arity": 5, "outputs": 1, "accepts_activation": True, "roles": ['input', 'feature', 'time', 'bias', 'state'], "attrs": ['num_filters', 'num_units', 'memory_size'], "layout": "row_major", "backend": "svdf", "matrix": 'svdf', "dtype_quant": ['fp32/none'], "onnx": [], "tflite": ['SVDF'], "grad": "no-grad", "tests": []},
    "embedding": {"code": 22, "handler": "embedding", "lowering": "direct", "arity_min": 2, "arity": 2, "outputs": 1, "accepts_activation": True, "roles": ['table', 'indices'], "attrs": ['tokens'], "layout": "row_major", "backend": "embedding", "matrix": 'embedding', "dtype_quant": ['fp32/none', 'int8/none', 'fp16/none'], "onnx": [], "tflite": [], "grad": "done", "tests": ['ComposedGrad/EmbeddingIsDifferentiableAsAnAccumulatingScatter', 'decoder-executor-parity', 'minimind', 'test_package/test/unit/graph_blob_minimind_executor.cpp::GraphBlobMinimindExecutor.MatchesTheInterpreterBitForBit']},
    "attention": {"code": 23, "handler": "attention", "lowering": "direct", "arity_min": 3, "arity": 3, "outputs": 1, "accepts_activation": True, "roles": ['query', 'key', 'value'], "attrs": ['heads', 'scale', 'causal'], "layout": "row_major", "backend": "attention", "matrix": 'attention', "dtype_quant": ['fp32/none', 'int8/tensor', 'fp16/none'], "onnx": [], "tflite": [], "grad": "done", "tests": ['ComposedGrad/AttentionIsDifferentiableThroughTheSoftmaxShift', 'decoder-executor-parity', 'minimind', 'test_package/test/unit/graph_blob_minimind_executor.cpp::GraphBlobMinimindExecutor.MatchesTheInterpreterBitForBit']},
    "attention_cache": {"code": 24, "handler": "attention_cache", "lowering": "direct", "arity_min": 5, "arity": 5, "outputs": 1, "accepts_activation": True, "roles": ['query', 'key', 'value', 'k_cache', 'v_cache'], "attrs": ['heads', 'position', 'scale'], "layout": "row_major", "backend": "attention_cache", "matrix": 'attention_cache', "dtype_quant": ['fp32/none', 'int8/tensor', 'fp16/none'], "onnx": [], "tflite": [], "grad": "done", "tests": ['ComposedGrad/AttentionCacheBacksGradientIntoTheKeys', 'minimind']},
    "rms_norm": {"code": 25, "handler": "rms_norm", "lowering": "direct", "arity_min": 2, "arity": 2, "outputs": 1, "accepts_activation": True, "roles": ['input', 'weight'], "attrs": ['epsilon'], "layout": "row_major", "backend": "rms_norm", "matrix": 'rms_norm', "dtype_quant": ['fp32/none', 'int8/tensor', 'fp16/none'], "onnx": [], "tflite": [], "grad": "done", "tests": ['ComposedGrad/RmsNormIsDifferentiableAsItsOwnArithmetic', 'decoder-executor-parity', 'minimind', 'test_package/test/unit/graph_blob_minimind_executor.cpp::GraphBlobMinimindExecutor.MatchesTheInterpreterBitForBit']},
    "rope": {"code": 26, "handler": "rope", "lowering": "direct", "arity_min": 3, "arity": 3, "outputs": 1, "accepts_activation": True, "roles": ['input', 'cos', 'sin'], "attrs": ['positions', 'start'], "layout": "row_major", "backend": "rope", "matrix": 'rope', "dtype_quant": ['fp32/none', 'int8/tensor', 'fp16/none'], "onnx": [], "tflite": [], "grad": "done", "tests": ['ComposedGrad/RopeIsDifferentiableAsTheTransposedRotation', 'decoder-executor-parity', 'minimind', 'test_package/test/unit/graph_blob_minimind_executor.cpp::GraphBlobMinimindExecutor.MatchesTheInterpreterBitForBit']},
    "nms": {"code": 27, "handler": "nms", "lowering": "declined", "arity_min": 2, "arity": 2, "outputs": 2, "accepts_activation": False, "roles": ['boxes', 'scores'], "attrs": ['max_output_size', 'iou_threshold', 'score_threshold'], "layout": "any", "backend": "nms", "matrix": 'nms', "dtype_quant": ['fp32/none'], "onnx": [], "tflite": ['NON_MAX_SUPPRESSION_V4', 'NON_MAX_SUPPRESSION_V5'], "grad": "no-grad", "tests": ['nms']},
    "output": {"code": 28, "handler": "output", "lowering": "declaration", "arity_min": 1, "arity": 16, "outputs": 0, "accepts_activation": False, "roles": ['value'], "attrs": [], "layout": "any", "backend": "output", "matrix": None, "dtype_quant": [], "onnx": [], "tflite": [], "grad": "none", "tests": []},
    "activation": {"code": 29, "handler": "activation", "lowering": "activated", "arity_min": 1, "arity": 1, "outputs": 1, "accepts_activation": False, "roles": ['input'], "attrs": ['act'], "layout": "any", "backend": "activation", "matrix": None, "dtype_quant": [], "onnx": [], "tflite": [], "grad": "none", "tests": []},
    "quantize": {"code": 30, "handler": "quantize", "lowering": "direct", "arity_min": 1, "arity": 1, "outputs": 1, "accepts_activation": True, "roles": ['input'], "attrs": [], "layout": "any", "backend": "quantize", "matrix": 'quantize', "dtype_quant": ['fp32/tensor'], "onnx": ['QuantizeLinear'], "tflite": ['QUANTIZE'], "grad": "no-grad", "tests": []},
    "dequantize": {"code": 31, "handler": "dequantize", "lowering": "direct", "arity_min": 1, "arity": 1, "outputs": 1, "accepts_activation": True, "roles": ['input'], "attrs": [], "layout": "any", "backend": "dequantize", "matrix": 'dequantize', "dtype_quant": ['int8/tensor'], "onnx": ['DequantizeLinear'], "tflite": ['DEQUANTIZE'], "grad": "no-grad", "tests": []},
    "matmul": {"code": 32, "handler": "matmul", "lowering": "direct", "arity_min": 2, "arity": 2, "outputs": 1, "accepts_activation": True, "roles": ['lhs', 'rhs'], "attrs": ['m', 'k', 'n', 'transpose_b'], "layout": "row_major", "backend": "matmul", "matrix": 'matmul', "dtype_quant": ['fp32/none', 'int8/tensor', 'fp16/none'], "onnx": ['MatMul'], "tflite": [], "grad": "done", "tests": ['GradMatmul/MatchesTheDoubleReferenceInBothTransposeCases', 'matmul']},
    "leaky_relu": {"code": 33, "handler": "leaky_relu", "lowering": "direct", "arity_min": 2, "arity": 2, "outputs": 1, "accepts_activation": True, "roles": ['input', 'alpha'], "attrs": [], "layout": "any", "backend": "leaky_relu", "matrix": 'leaky_relu', "dtype_quant": ['fp32/none', 'fp16/none'], "onnx": ['LeakyRelu'], "tflite": ['LEAKY_RELU'], "grad": "done", "tests": ['GradLeakyRelu/MatchesCentralDifference']},
    "lut": {"code": 34, "handler": "lut", "lowering": "direct", "arity_min": 2, "arity": 2, "outputs": 1, "accepts_activation": True, "roles": ['input', 'table'], "attrs": [], "layout": "any", "backend": "lut", "matrix": 'lut', "dtype_quant": ['int8/tensor'], "onnx": [], "tflite": [], "grad": "no-grad", "tests": []},
    "dequantize_i4": {"code": 35, "handler": "dequantize_i4", "lowering": "direct", "arity_min": 2, "arity": 2, "outputs": 1, "accepts_activation": True, "roles": ['input', 'group_scales'], "attrs": [], "layout": "any", "backend": "dequantize_i4", "matrix": 'dequantize_i4', "dtype_quant": ['int8/group'], "onnx": [], "tflite": [], "grad": "no-grad", "tests": []},
    "split": {"code": 36, "handler": "split", "lowering": "direct", "arity_min": 1, "arity": 1, "outputs": 2, "accepts_activation": True, "roles": ['input'], "attrs": ['axis'], "layout": "any", "backend": "split", "matrix": 'split', "dtype_quant": ['fp32/none', 'int8/none', 'fp16/none'], "onnx": ['Split'], "tflite": [], "grad": "no-grad", "tests": ['detector-neck-numerics']},
    "stateful_scan": {"code": 37, "handler": "stateful_scan", "lowering": "direct", "arity_min": 4, "arity": 4, "outputs": 1, "accepts_activation": False, "roles": ['x', 'a', 'b', 's0'], "attrs": [], "layout": "any", "backend": "stateful_scan", "matrix": 'stateful_scan', "dtype_quant": ['fp32/none'], "onnx": [], "tflite": [], "grad": "no-grad", "tests": []},
    "sparse_conditional": {"code": 38, "handler": "sparse_conditional", "lowering": "direct", "arity_min": 3, "arity": 3, "outputs": 1, "accepts_activation": False, "roles": ['gate', 'branch0', 'branch1'], "attrs": [], "layout": "any", "backend": "sparse_conditional", "matrix": 'sparse_conditional', "dtype_quant": ['fp32/none'], "onnx": [], "tflite": [], "grad": "no-grad", "tests": []},
    "gather": {"code": 39, "handler": "gather", "lowering": "direct", "arity_min": 2, "arity": 2, "outputs": 1, "accepts_activation": False, "roles": ['data', 'index'], "attrs": [], "layout": "any", "backend": "gather", "matrix": 'gather', "dtype_quant": ['fp32/none'], "onnx": [], "tflite": [], "grad": "no-grad", "tests": []},
}

ATTR_SCHEMA_VERSION = 1
ATTR_SCHEMA = {
    "act": {"type": "activation", "default": 'none', "values": ['none', 'relu', 'relu_n1_to_1', 'relu6', 'tanh', 'sign_bit', 'hard_swish', 'hard_sigmoid', 'silu', 'sigmoid']},
    "axis": {"type": "u32", "default": None, "values": []},
    "causal": {"type": "bool", "default": False, "values": []},
    "clip": {"type": "f32", "default": 0.0, "values": []},
    "dilation": {"type": "u32x2", "default": [1, 1], "values": []},
    "dirs": {"type": "u32", "default": 1, "values": []},
    "end": {"type": "i64x4", "default": None, "values": []},
    "epsilon": {"type": "f32", "default": None, "values": []},
    "form": {"type": "u32", "default": 0, "values": []},
    "groups": {"type": "u32", "default": 1, "values": []},
    "heads": {"type": "u32", "default": None, "values": []},
    "hidden": {"type": "u32", "default": None, "values": []},
    "hidden_size": {"type": "u32", "default": None, "values": []},
    "input_size": {"type": "u32", "default": None, "values": []},
    "iou_threshold": {"type": "f32", "default": None, "values": []},
    "k": {"type": "u32", "default": None, "values": []},
    "kernel": {"type": "u32x2", "default": None, "values": []},
    "m": {"type": "u32", "default": None, "values": []},
    "max_output_size": {"type": "u32", "default": None, "values": []},
    "memory_size": {"type": "u32", "default": None, "values": []},
    "mode": {"type": "enum", "default": None, "values": ['nearest', 'bilinear']},
    "n": {"type": "u32", "default": None, "values": []},
    "num_filters": {"type": "u32", "default": None, "values": []},
    "num_units": {"type": "u32", "default": None, "values": []},
    "out_dims": {"type": "i64x4", "default": None, "values": []},
    "pad": {"type": "u32x2", "default": [0, 0], "values": []},
    "pads": {"type": "u32x8", "default": None, "values": []},
    "perm": {"type": "u32x4", "default": None, "values": []},
    "position": {"type": "u32", "default": 0, "values": []},
    "positions": {"type": "u32", "default": None, "values": []},
    "rank": {"type": "u32", "default": None, "values": []},
    "scale": {"type": "f32", "default": 1.0, "values": []},
    "score_threshold": {"type": "f32", "default": None, "values": []},
    "start": {"type": "i64x4", "default": None, "values": []},
    "step": {"type": "i64x4", "default": None, "values": []},
    "stride": {"type": "u32x2", "default": [1, 1], "values": []},
    "timesteps": {"type": "u32", "default": None, "values": []},
    "tokens": {"type": "u32", "default": None, "values": []},
    "transpose_b": {"type": "bool", "default": False, "values": []},
}

ACT = {
    "none": 0,
    "relu": 1,
    "relu_n1_to_1": 2,
    "relu6": 3,
    "tanh": 4,
    "sign_bit": 5,
    "hard_swish": 6,
    "hard_sigmoid": 7,
    "silu": 8,
    "sigmoid": 9,
}

STRUCTURE_CLASSES_VERSION = 1
STRUCTURE_CLASSES = {
    "A": {"name": "static_dense", "code": 0, "scope": "graph"},
    "B": {"name": "stateful_scan", "code": 1, "scope": "graph"},
    "C": {"name": "sparse_conditional", "code": 2, "scope": "graph"},
    "D": {"name": "irregular_dataop", "code": 3, "scope": "graph"},
    "E": {"name": "bounded_shape", "code": 4, "scope": "graph"},
    "F": {"name": "host_orchestration", "code": 5, "scope": "boundary"},
    "G": {"name": "deploy_envelope", "code": 6, "scope": "boundary"},
}

QUANT = {
    "none": 0,
    "tensor": 1,
    "channel": 2,
    "group": 3,
}

QUANT_INFO = {
    "none": {"code": 0, "mapped": "INFR_QUANT_NONE", "uses_scale": False, "uses_zero_point": False, "per_channel": False, "per_group": False},
    "tensor": {"code": 1, "mapped": "INFR_QUANT_PER_TENSOR", "uses_scale": True, "uses_zero_point": True, "per_channel": False, "per_group": False},
    "channel": {"code": 2, "mapped": "INFR_QUANT_PER_CHANNEL", "uses_scale": True, "uses_zero_point": True, "per_channel": True, "per_group": False},
    "group": {"code": 3, "mapped": "INFR_QUANT_PER_GROUP", "uses_scale": True, "uses_zero_point": False, "per_channel": False, "per_group": True},
}

DTYPE_F32 = 1
DTYPE_I8 = 2
DTYPE_I32 = 3
DTYPE_F16 = 4
DTYPE_BF16 = 5

ELEM_SIZE = {
    1: 4,
    2: 1,
    3: 4,
    4: 2,
    5: 2,
}

DTYPE_NAMES = {
    1: "f32",
    2: "i8",
    3: "i32",
    4: "f16",
    5: "bf16",
}

BUILTIN_DTYPES = {
    "f32": {"mapped": "INFR_DTYPE_F32", "width": 4, "float": True, "signed": True, "stored_code": 1, "numpy": "float32", "onnx": "FLOAT", "onnx_code": 1, "tflite": "FLOAT32", "tflite_code": 0, "quant_kinds": ['none', 'tensor']},
    "i8": {"mapped": "INFR_DTYPE_I8", "width": 1, "float": False, "signed": True, "stored_code": 2, "numpy": "int8", "onnx": "INT8", "onnx_code": 3, "tflite": "INT8", "tflite_code": 9, "quant_kinds": ['none', 'tensor', 'channel', 'group']},
    "u8": {"mapped": "INFR_DTYPE_U8", "width": 1, "float": False, "signed": False, "stored_code": None, "numpy": "uint8", "onnx": "UINT8", "onnx_code": 2, "tflite": "UINT8", "tflite_code": 3, "quant_kinds": ['none']},
    "i16": {"mapped": "INFR_DTYPE_I16", "width": 2, "float": False, "signed": True, "stored_code": None, "numpy": "int16", "onnx": "INT16", "onnx_code": 5, "tflite": "INT16", "tflite_code": 7, "quant_kinds": ['tensor']},
    "i32": {"mapped": "INFR_DTYPE_I32", "width": 4, "float": False, "signed": True, "stored_code": 3, "numpy": "int32", "onnx": "INT32", "onnx_code": 6, "tflite": "INT32", "tflite_code": 2, "quant_kinds": ['tensor']},
    "f16": {"mapped": "INFR_DTYPE_F16", "width": 2, "float": True, "signed": True, "stored_code": 4, "numpy": "float16", "onnx": "FLOAT16", "onnx_code": 10, "tflite": "FLOAT16", "tflite_code": 1, "quant_kinds": ['none']},
    "bf16": {"mapped": "INFR_DTYPE_BF16", "width": 2, "float": True, "signed": True, "stored_code": 5, "numpy": "uint16", "onnx": "BFLOAT16", "onnx_code": 16, "tflite": "BFLOAT16", "tflite_code": 18, "quant_kinds": ['none']},
}
