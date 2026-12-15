// digit-recognizer.cxx -- the handwritten-digit application: run one tiny CNN
// over ten MNIST test images through the public blob-graph API.
//
// Usage: digit-recognizer <fixture-dir>
// The fixture directory contains digit.blob, sample_images.f32,
// sample_labels.i32 and expect_logits.f32.
#include <infinfer/infinfer.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {

std::vector<unsigned char> read_file(const std::string& path)
{
    std::ifstream stream(path, std::ios::binary);
    return std::vector<unsigned char>(std::istreambuf_iterator<char>(stream),
                                      std::istreambuf_iterator<char>());
}

int fail(const char* what, int status)
{
    std::fprintf(stderr, "%s failed: %d\n", what, status);
    return 1;
}

float max_abs_diff(const float* a, const float* b, int count)
{
    float worst = 0.0F;
    for (int i = 0; i < count; ++i) {
        const float diff = std::fabs(a[i] - b[i]);
        if (diff > worst) {
            worst = diff;
        }
    }
    return worst;
}

int argmax(const float* logits, int count)
{
    int best = 0;
    for (int i = 1; i < count; ++i) {
        if (logits[i] > logits[best]) {
            best = i;
        }
    }
    return best;
}

float softmax_probability(const float* logits, int count, int index)
{
    float max_value = logits[0];
    for (int i = 1; i < count; ++i) {
        if (logits[i] > max_value) {
            max_value = logits[i];
        }
    }
    float total = 0.0F;
    for (int i = 0; i < count; ++i) {
        total += std::exp(logits[i] - max_value);
    }
    return std::exp(logits[index] - max_value) / total;
}

} // namespace

int main(int argc, char** argv)
{
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <fixture-dir>\n", argv[0]);
        return 2;
    }
    const std::string directory = argv[1];
    const std::vector<unsigned char> blob_bytes = read_file(directory + "/digit.blob");
    const std::vector<unsigned char> image_bytes = read_file(directory + "/sample_images.f32");
    const std::vector<unsigned char> label_bytes = read_file(directory + "/sample_labels.i32");
    const std::vector<unsigned char> expect_bytes = read_file(directory + "/expect_logits.f32");
    if (blob_bytes.empty() || image_bytes.empty() || label_bytes.size() != 10U * 4U ||
        expect_bytes.size() != 10U * 10U * 4U) {
        std::fprintf(stderr, "cannot read the digit fixture under %s\n", directory.c_str());
        return 1;
    }

    infr_blob_graph blob{};
    int status = infr_blob_graph_open(blob_bytes.data(),
                                      static_cast<uint32_t>(blob_bytes.size()), &blob);
    if (status != INFR_OK) {
        return fail("infr_blob_graph_open", status);
    }
    infr_blob_plan plan{};
    status = infr_blob_graph_plan(&blob, &plan);
    if (status != INFR_OK) {
        return fail("infr_blob_graph_plan", status);
    }

    std::vector<infr_graph_slot> slots(plan.slot_count);
    std::vector<infr_graph_node> nodes(plan.node_count);
    std::vector<uint32_t> edges(plan.edge_count);
    std::vector<uint64_t> params((static_cast<std::size_t>(plan.param_bytes) + 7U) / 8U);
    void* param_arena = params.empty() ? nullptr : static_cast<void*>(params.data());
    status = infr_blob_graph_build(&blob, slots.data(), plan.slot_count, nodes.data(),
                                   plan.node_count, edges.data(), plan.edge_count,
                                   param_arena, plan.param_bytes);
    if (status != INFR_OK) {
        return fail("infr_blob_graph_build", status);
    }

    const uint32_t scratch = 65536U;
    std::vector<unsigned char> workspace_bytes(plan.workspace_bytes + scratch, 0U);
    std::vector<unsigned char> state_bytes(plan.state_bytes ? plan.state_bytes : 64U, 0U);
    infr_workspace workspace{};
    infr_state_region state{};
    status = infr_workspace_init(&workspace, workspace_bytes.data(),
                                 static_cast<uint32_t>(workspace_bytes.size()));
    if (status != INFR_OK) {
        return fail("infr_workspace_init", status);
    }
    status = infr_state_init(&state, state_bytes.data(),
                             static_cast<uint32_t>(state_bytes.size()));
    if (status != INFR_OK) {
        return fail("infr_state_init", status);
    }
    status = infr_kernel_init();
    if (status != INFR_OK) {
        return fail("infr_kernel_init", status);
    }

    infr_graph graph{};
    status = infr_graph_init(&graph, INFR_GRAPH_EVAL, slots.data(), plan.slot_count,
                             nodes.data(), plan.node_count, &workspace, nullptr, &state);
    if (status != INFR_OK) {
        return fail("infr_graph_init", status);
    }
    const int32_t constants = infr_blob_graph_constants(&blob, &graph);
    if (constants < 0) {
        return fail("infr_blob_graph_constants", constants);
    }
    status = infr_state_seal(&state);
    if (status != INFR_OK) {
        return fail("infr_state_seal", status);
    }

    uint32_t input_index = 0U;
    uint32_t output_index = 0U;
    status = infr_blob_graph_slot_index(&blob, "image", &input_index);
    if (status != INFR_OK) {
        return fail("infr_blob_graph_slot_index(image)", status);
    }
    status = infr_blob_graph_slot_index(&blob, "logits", &output_index);
    if (status != INFR_OK) {
        return fail("infr_blob_graph_slot_index(logits)", status);
    }
    void* input = infr_graph_slot_data(&graph, input_index);
    if (input == nullptr) {
        return fail("infr_graph_slot_data(image)", INFR_ERR_INVALID_ARGUMENT);
    }

    const unsigned char* labels = label_bytes.data();
    const float* expected = reinterpret_cast<const float*>(expect_bytes.data());
    const float* images = reinterpret_cast<const float*>(image_bytes.data());
    int correct = 0;
    float worst_gap = 0.0F;
    std::printf("digit fixture: %u blob nodes/%u blob slots -> %u graph nodes/%u graph slots, "
                "%d constants, %u B\n",
                blob.node_count, blob.slot_count, plan.node_count, plan.slot_count,
                static_cast<int>(constants), static_cast<unsigned>(blob_bytes.size()));
    for (int sample = 0; sample < 10; ++sample) {
        std::memcpy(input, images + sample * 784, 784U * sizeof(float));
        status = infr_graph_forward(&graph);
        if (status != INFR_OK) {
            return fail("infr_graph_forward", status);
        }
        const auto* logits = static_cast<const float*>(infr_graph_slot_data(&graph, output_index));
        if (logits == nullptr) {
            return fail("infr_graph_slot_data(logits)", INFR_ERR_INVALID_ARGUMENT);
        }
        const int predicted = argmax(logits, 10);
        int label = 0;
        std::memcpy(&label, labels + sample * 4U, sizeof label);
        if (predicted == label) {
            ++correct;
        }
        const float gap = max_abs_diff(logits, expected + sample * 10, 10);
        if (gap > worst_gap) {
            worst_gap = gap;
        }
        const float probability = softmax_probability(logits, 10, predicted);
        std::printf("sample %d: predicted %d, label %d, top-1 probability %.4f%s\n",
                    sample, predicted, label, probability, predicted == label ? "" : " MISMATCH");
    }
    std::printf("summary: %d/10 samples match labels; max|logits - ONNX Runtime| = %.3e\n",
                correct, worst_gap);
    if (correct != 10 || worst_gap > 1e-4F) {
        return 1;
    }
    return 0;
}
