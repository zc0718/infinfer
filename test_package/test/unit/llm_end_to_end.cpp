// Conan::ImportStart
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <infinfer/infinfer.h>

#include "blob_graph.hpp"
// Conan::ImportEnd

/*!
 * @ingroup group_runtime
 * @file llm_end_to_end.cpp
 *
 * @brief [en] M1 non-ABI LLM end-to-end example: a toy tokenizer, chat template and greedy
 *            sampler around the committed `minimind_decode` blob, driven through the public
 *            blob bridge and `infr_graph_advance` with the graph's KV-cache nodes.
 * @brief [zh] M1 非 ABI 的 LLM 端到端示例：围绕已提交的 `minimind_decode` blob 的玩具分词器、
 *            chat 模板与贪心采样器，走公开 blob 桥与 `infr_graph_advance`（含图内 KV 缓存节点）。
 * @note [en] Everything in this file is an example, not a public library contract: the vocabulary,
 *            template and sampler live in `test_package` only, and the golden input/output is
 *            `resources/kat/llm_example.golden`.
 * @note [zh] 本文件全部是示例而非库承诺：词表、模板与采样器只住在 `test_package`，金样输入/输出在
 *            `resources/kat/llm_example.golden`。
 * @since 0.1.0
 */

namespace {

struct Golden {
    std::string model;
    std::string prompt;
    std::string chat_template;
    std::string sampler;
    std::string decode_text;
    std::vector<std::int32_t> prompt_tokens;
    std::vector<std::int32_t> decode_tokens;
};

std::vector<std::string> split_lines(const std::string& path) {
    std::ifstream stream(path);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(stream, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (!line.empty() && line[0] != '#') {
            lines.push_back(line);
        }
    }
    return lines;
}

std::vector<std::int32_t> parse_ids(const std::string& text) {
    std::vector<std::int32_t> ids;
    std::stringstream stream(text);
    std::string item;
    while (std::getline(stream, item, ',')) {
        ids.push_back(static_cast<std::int32_t>(std::stoi(item)));
    }
    return ids;
}

Golden read_golden(const std::string& path) {
    Golden golden;
    for (const std::string& line : split_lines(path)) {
        const std::size_t equals = line.find('=');
        if (equals == std::string::npos) {
            continue;
        }
        const std::string key = line.substr(0U, equals);
        const std::string value = line.substr(equals + 1U);
        if (key == "model") {
            golden.model = value;
        } else if (key == "prompt") {
            golden.prompt = value;
        } else if (key == "template") {
            golden.chat_template = value;
        } else if (key == "prompt_tokens") {
            golden.prompt_tokens = parse_ids(value);
        } else if (key == "sampler") {
            golden.sampler = value;
        } else if (key == "decode_tokens") {
            golden.decode_tokens = parse_ids(value);
        } else if (key == "decode_text") {
            golden.decode_text = value;
        }
    }
    return golden;
}

std::map<std::string, std::int32_t> toy_vocabulary() {
    return {
        {"<pad>", 0},
        {"<|im_start|>", 1},
        {"<|im_end|>", 2},
        {"assistant", 3},
        {":", 4},
        {"user", 5},
        {"hi", 9},
        {"?", 17},
    };
}

std::map<std::int32_t, std::string> toy_inverse_vocabulary() {
    std::map<std::int32_t, std::string> inverse;
    for (const auto& item : toy_vocabulary()) {
        inverse[item.second] = item.first;
    }
    return inverse;
}

std::string render_chat(const std::string& pattern, const std::string& prompt) {
    const std::string slot = "{prompt}";
    const std::size_t at = pattern.find(slot);
    if (at == std::string::npos) {
        return pattern;
    }
    return pattern.substr(0U, at) + prompt + pattern.substr(at + slot.size());
}

std::vector<std::int32_t> tokenize(const std::string& text) {
    const std::map<std::string, std::int32_t> vocabulary = toy_vocabulary();
    std::stringstream stream(text);
    std::vector<std::int32_t> ids;
    std::string word;
    while (stream >> word) {
        const auto found = vocabulary.find(word);
        if (found == vocabulary.end()) {
            return {};
        }
        ids.push_back(found->second);
    }
    return ids;
}

std::string detokenize(const std::vector<std::int32_t>& ids) {
    const std::map<std::int32_t, std::string> inverse = toy_inverse_vocabulary();
    std::string text;
    for (std::size_t i = 0U; i < ids.size(); ++i) {
        const auto found = inverse.find(ids[i]);
        if (i != 0U) {
            text += ' ';
        }
        text += found == inverse.end() ? ("<t" + std::to_string(ids[i]) + ">") : found->second;
    }
    return text;
}

std::vector<std::int32_t> greedy_sample(const std::vector<float>& logits, std::uint32_t rows,
                                        std::uint32_t vocab) {
    std::vector<std::int32_t> tokens;
    for (std::uint32_t row = 0U; row < rows; ++row) {
        const float* values = logits.data() + (static_cast<std::size_t>(row) * vocab);
        std::uint32_t best = 0U;
        for (std::uint32_t i = 1U; i < vocab; ++i) {
            if (values[i] > values[best]) {
                best = i;
            }
        }
        tokens.push_back(static_cast<std::int32_t>(best));
    }
    return tokens;
}

std::vector<std::uint8_t> read_bytes(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    return std::vector<std::uint8_t>((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
}

bool read_embedded_tokens(const std::vector<std::uint8_t>& bytes, std::vector<std::int32_t>* tokens,
                          std::string* why) {
    infrb::Blob blob;
    if (!infrb::parse(bytes, &blob, why)) {
        return false;
    }
    tokens->clear();
    for (std::uint32_t step = 0U; step < 3U; ++step) {
        const std::string name = "tok" + std::to_string(step);
        const infrb::Slot* found = nullptr;
        for (const auto& slot : blob.slots) {
            if (slot.name == name) {
                found = &slot;
                break;
            }
        }
        if (found == nullptr || found->byte_len != sizeof(std::int32_t)) {
            *why = "missing or malformed " + name;
            return false;
        }
        std::int32_t token = 0;
        std::memcpy(&token, blob.bytes.data() + found->payload, sizeof(token));
        tokens->push_back(token);
    }
    return true;
}

bool run_graph_with_advance(const std::vector<std::uint8_t>& bytes, std::vector<float>* leaf_values,
                            std::uint32_t* rows, std::uint32_t* vocab, std::string* why) {
    infr_blob_graph blob{};
    if (infr_blob_graph_open(bytes.data(), static_cast<std::uint32_t>(bytes.size()), &blob) != INFR_OK) {
        *why = "infr_blob_graph_open refused the fixture";
        return false;
    }
    infr_blob_plan plan{};
    if (infr_blob_graph_plan(&blob, &plan) != INFR_OK) {
        *why = "infr_blob_graph_plan refused the fixture";
        return false;
    }
    std::vector<infr_graph_slot> slots(plan.slot_count);
    std::vector<infr_graph_node> nodes(plan.node_count);
    std::vector<std::uint32_t> edges(plan.edge_count);
    struct alignas(8) ParamWord {
        std::uint8_t bytes[8]{};
    };
    std::vector<ParamWord> params((static_cast<std::size_t>(plan.param_bytes) + 7U) / 8U);
    if (infr_blob_graph_build(&blob, plan.slot_count != 0U ? slots.data() : nullptr, plan.slot_count,
                              plan.node_count != 0U ? nodes.data() : nullptr, plan.node_count,
                              plan.edge_count != 0U ? edges.data() : nullptr, plan.edge_count,
                              params.empty() ? nullptr : static_cast<void*>(params.data()),
                              plan.param_bytes) != INFR_OK) {
        *why = "infr_blob_graph_build refused the fixture";
        return false;
    }
    std::vector<std::uint8_t> workspace_bytes(plan.workspace_bytes + (1U << 20U), 0U);
    std::vector<std::uint8_t> state_bytes(plan.state_bytes, 0U);
    infr_workspace workspace{};
    infr_state_region state{};
    if (infr_workspace_init(&workspace, workspace_bytes.data(), workspace_bytes.size()) != INFR_OK ||
        infr_state_init(&state, state_bytes.data(), state_bytes.size()) != INFR_OK) {
        *why = "legs failed to initialise";
        return false;
    }
    infr_graph graph{};
    if (infr_graph_init(&graph, INFR_GRAPH_EVAL, slots.data(), static_cast<std::uint32_t>(slots.size()),
                        nodes.data(), static_cast<std::uint32_t>(nodes.size()), &workspace, nullptr,
                        &state) != INFR_OK) {
        *why = "infr_graph_init refused the translated graph";
        return false;
    }
    const std::int32_t copied = infr_blob_graph_constants(&blob, &graph);
    if (copied < 0 || infr_state_seal(&state) != INFR_OK) {
        *why = "constant slots were not copied";
        return false;
    }
    if (infr_graph_advance(&graph, 1U) != INFR_OK) {
        *why = "infr_graph_advance failed";
        return false;
    }
    infr_blob_node last{};
    if (infr_blob_graph_node(&blob, blob.node_count - 1U, &last) != INFR_OK || last.output_count != 1U) {
        *why = "the last node does not produce a leaf";
        return false;
    }
    const auto* leaf = static_cast<const float*>(infr_graph_slot_data(&graph, last.outputs[0]));
    infr_blob_slot leaf_slot{};
    if (leaf == nullptr || infr_blob_graph_slot(&blob, last.outputs[0], &leaf_slot) != INFR_OK ||
        leaf_slot.rank != 2U) {
        *why = "the leaf slot did not decode";
        return false;
    }
    *rows = leaf_slot.dims[0];
    *vocab = leaf_slot.dims[1];
    const std::size_t count = static_cast<std::size_t>(*rows) * (*vocab);
    leaf_values->assign(leaf, leaf + count);
    return true;
}

} // namespace

TEST(LlmEndToEnd, ToyTokenizerTemplateAndGreedySamplerProduceGoldenThroughAdvanceAndKv) {
    const std::string resource_root = std::string(RESOURCES_PATH);
    const Golden golden = read_golden(resource_root + "/kat/llm_example.golden");
    ASSERT_FALSE(golden.model.empty());
    ASSERT_EQ("greedy-argmax", golden.sampler);

    const std::string rendered = render_chat(golden.chat_template, golden.prompt);
    const std::vector<std::int32_t> prompt_tokens = tokenize(rendered);
    EXPECT_EQ(golden.prompt_tokens, prompt_tokens) << "tokenizer/chat template output";

    const std::vector<std::uint8_t> bytes = read_bytes(resource_root + "/" + golden.model);
    ASSERT_FALSE(bytes.empty());
    std::string why;
    std::vector<std::int32_t> embedded;
    ASSERT_TRUE(read_embedded_tokens(bytes, &embedded, &why)) << why;
    EXPECT_EQ(prompt_tokens, embedded) << "the blob's closed token slots must match the rendered prompt";

    ASSERT_EQ(INFR_OK, infr_kernel_init());
    ASSERT_EQ(INFR_OK, infr_kernel_set_tier(INFR_TIER_SCALAR));
    std::vector<float> logits;
    std::uint32_t rows = 0U;
    std::uint32_t vocab = 0U;
    ASSERT_TRUE(run_graph_with_advance(bytes, &logits, &rows, &vocab, &why)) << why;
    EXPECT_EQ(3U, rows);
    EXPECT_EQ(64U, vocab);
    EXPECT_EQ(static_cast<std::size_t>(rows) * vocab, logits.size());

    const std::vector<std::int32_t> generated = greedy_sample(logits, rows, vocab);
    EXPECT_EQ(golden.decode_tokens, generated);
    EXPECT_EQ(golden.decode_text, detokenize(generated));
}
