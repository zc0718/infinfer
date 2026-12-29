// Shared per-image decode + greedy NMS selection for the detector blob tests.
#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <infinfer/infinfer.h>

#include "blob_graph.hpp"

inline std::vector<std::int32_t> select_boxes(const std::vector<float>& boxes, const std::vector<float>& scores,
                                              std::uint32_t box_count, std::uint32_t corner_count) {
    const std::uint32_t box_dims[2] = {box_count, corner_count};
    const std::uint32_t score_dims[1] = {box_count};
    infr_shape box_shape{};
    infr_shape score_shape{};
    infr_tensor box_tensor{};
    infr_tensor score_tensor{};
    EXPECT_EQ(INFR_OK, infr_shape_init(&box_shape, 2U, box_dims));
    EXPECT_EQ(INFR_OK, infr_shape_init(&score_shape, 1U, score_dims));
    EXPECT_EQ(INFR_OK, infr_tensor_init(&box_tensor, const_cast<float*>(boxes.data()), INFR_DTYPE_F32, &box_shape));
    EXPECT_EQ(INFR_OK, infr_tensor_init(&score_tensor, const_cast<float*>(scores.data()), INFR_DTYPE_F32,
                                        &score_shape));
    std::vector<std::int32_t> chosen(32U, -1);
    std::uint32_t count = 0U;
    infr_nms_params params{};
    params.max_output_size = 32U;
    params.iou_threshold = 0.15F;
    params.score_threshold = 0.68F;
    std::vector<float> scratch(8192U, 0.0F);
    infr_workspace nms_workspace{};
    EXPECT_EQ(INFR_OK, infr_workspace_init(&nms_workspace, scratch.data(), scratch.size() * sizeof(float)));
    EXPECT_EQ(INFR_OK, infr_nms_f32(&box_tensor, &score_tensor, &params, chosen.data(), &count, &nms_workspace));
    chosen.resize(count);
    return chosen;
}

inline bool prepare_fp32_detector_outputs(infrb::Blob* fp32, std::vector<float>* fp32_arena,
                                          const std::vector<float>& image, std::string* err,
                                          std::vector<float>* boxes, std::vector<float>* scores) {
    constexpr std::uint32_t kBoxes = 256U;
    constexpr std::uint32_t kCorners = 4U;
    std::uint32_t boxes_slot = 0xFFFFFFFFU;
    std::uint32_t scores_slot = 0xFFFFFFFFU;
    for (std::uint32_t index = 0; index < fp32->slots.size(); ++index) {
        if (fp32->slots[index].name == "cat_4") {
            boxes_slot = index;
        }
        if (fp32->slots[index].name == "conv2d_15") {
            scores_slot = index;
        }
    }
    if (boxes_slot == 0xFFFFFFFFU || scores_slot == 0xFFFFFFFFU) {
        return false;
    }
    boxes->assign(static_cast<std::size_t>(kBoxes) * kCorners, 0.0F);
    std::memcpy(boxes->data(), infrb::detail::slot_data(*fp32, fp32_arena->data(), boxes_slot),
                boxes->size() * sizeof(float));
    std::size_t score_node = fp32->nodes.size();
    for (std::size_t index = 0; index < fp32->nodes.size(); ++index) {
        const infrb::Node& node = fp32->nodes[index];
        for (std::uint32_t k = 0; k < node.out_count; ++k) {
            if (node.refs[node.in_count + k] == scores_slot) {
                score_node = index;
            }
        }
    }
    if (score_node >= fp32->nodes.size()) {
        return false;
    }
    infrb::Blob prefix = *fp32;
    prefix.nodes.resize(score_node + 1U);
    std::vector<float> prefix_arena(static_cast<std::size_t>(prefix.arena_floats), 0.0F);
    alignas(8) std::uint8_t scratch[65536] = {};
    infr_workspace workspace{};
    if (infr_workspace_init(&workspace, scratch, sizeof(scratch)) != INFR_OK) {
        return false;
    }
    std::memcpy(infrb::detail::slot_data(prefix, prefix_arena.data(), infrb::input_slot(prefix)), image.data(),
                image.size() * sizeof(float));
    if (!infrb::run(prefix, prefix_arena.data(), prefix_arena.size(), &workspace, err)) {
        return false;
    }
    const float* score_map = infrb::detail::slot_data(prefix, prefix_arena.data(), scores_slot);
    scores->assign(kBoxes, 0.0F);
    for (std::uint32_t box = 0; box < kBoxes; ++box) {
        float best = score_map[box * 3U];
        for (std::uint32_t c = 1U; c < 3U; ++c) {
            best = std::max(best, score_map[(box * 3U) + c]);
        }
        (*scores)[box] = best;
    }
    return true;
}

inline void decode_and_select(const std::vector<float>& fp32_boxes, const infrb::I8Blob& int8,
                              std::uint32_t boxes_i8, std::uint32_t scores_i8,
                              const std::vector<unsigned char>& i8_arena, const std::vector<std::size_t>& offsets,
                              std::vector<float>* fp32_scores, std::vector<float>* i8_boxes,
                              std::vector<float>* i8_scores, std::vector<std::int32_t>* fp32_selected,
                              std::vector<std::int32_t>* i8_selected) {
    constexpr std::uint32_t kBoxes = 256U;
    constexpr std::uint32_t kCorners = 4U;
    const float boxes_scale = int8.slots[boxes_i8].scale;
    const float boxes_zp = static_cast<float>(int8.slots[boxes_i8].zero_point);
    const float scores_scale = int8.slots[scores_i8].scale;
    const float scores_zp = static_cast<float>(int8.slots[scores_i8].zero_point);
    i8_boxes->assign(static_cast<std::size_t>(kBoxes) * kCorners, 0.0F);
    for (std::size_t i = 0; i < i8_boxes->size(); ++i) {
        const auto byte = static_cast<std::int8_t>(i8_arena[offsets[boxes_i8] + i]);
        (*i8_boxes)[i] = (static_cast<float>(byte) - boxes_zp) * boxes_scale;
    }
    i8_scores->assign(kBoxes, 0.0F);
    for (std::uint32_t box = 0; box < kBoxes; ++box) {
        float best = -1e30F;
        for (std::uint32_t c = 0U; c < 3U; ++c) {
            const auto byte = static_cast<std::int8_t>(i8_arena[offsets[scores_i8] + (box * 3U) + c]);
            best = std::max(best, (static_cast<float>(byte) - scores_zp) * scores_scale);
        }
        (*i8_scores)[box] = best;
    }
    *fp32_selected = select_boxes(fp32_boxes, *fp32_scores, kBoxes, kCorners);
    *i8_selected = select_boxes(*i8_boxes, *i8_scores, kBoxes, kCorners);
}
