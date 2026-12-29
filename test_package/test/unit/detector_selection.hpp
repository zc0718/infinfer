// Shared per-image decode + greedy NMS selection for the detector blob tests.
#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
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

inline void decode_and_select(const float* fp32_score_map, const std::vector<float>& fp32_boxes,
                              const infrb::I8Blob& int8, std::uint32_t boxes_i8, std::uint32_t scores_i8,
                              const std::vector<unsigned char>& i8_arena, const std::vector<std::size_t>& offsets,
                              std::vector<float>* fp32_scores, std::vector<float>* i8_boxes,
                              std::vector<float>* i8_scores, std::vector<std::int32_t>* fp32_selected,
                              std::vector<std::int32_t>* i8_selected) {
    constexpr std::uint32_t kBoxes = 256U;
    constexpr std::uint32_t kCorners = 4U;
    for (std::uint32_t box = 0; box < kBoxes; ++box) {
        float best = fp32_score_map[box * 3U];
        for (std::uint32_t c = 1U; c < 3U; ++c) {
            best = std::max(best, fp32_score_map[(box * 3U) + c]);
        }
        (*fp32_scores)[box] = best;
    }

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
