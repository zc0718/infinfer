// Shared contiguous-run / workspace-gather copy used by transpose and slice.
#pragma once

#include <cstddef>
#include <cstdint>

#include <infinfer/runtime/graph.h>

#include "shape_internal.hpp"

namespace infr_detail {

inline infr_status copy_strided_window(const infr_kernel_desc* copy, const unsigned char* src, unsigned char* dst,
                                       size_t element_bytes, uint32_t rank, const uint32_t* out_dims,
                                       const ptrdiff_t* in_delta, ptrdiff_t base, size_t total, bool allow_identity,
                                       infr_workspace* workspace) {
    if (allow_identity) {
        bool identity = true;
        ptrdiff_t expect = 1;
        for (uint32_t a = rank; a-- > 0U;) {
            if (in_delta[a] != expect) {
                identity = false;
                break;
            }
            expect *= static_cast<ptrdiff_t>(out_dims[a]);
        }
        if (identity) {
            const void* in1[1] = {src + (static_cast<size_t>(base) * element_bytes)};
            void* out1[1] = {dst};
            return copy->fn(in1, out1, static_cast<uint32_t>(total), nullptr);
        }
    }

    const uint32_t last = (rank > 0U && rank <= INFR_TENSOR_MAX_RANK) ? rank - 1U : 0U;
    if (in_delta[last] == 1) {
        const uint32_t run = out_dims[last];
        if (rank == 1U) {
            const void* in1[1] = {src + (static_cast<size_t>(base) * element_bytes)};
            void* out1[1] = {dst};
            return copy->fn(in1, out1, run, nullptr);
        }
        uint32_t idx[INFR_TENSOR_MAX_RANK] = {0U, 0U, 0U, 0U};
        ptrdiff_t offset = base;
        size_t written = 0U;
        for (;;) {
            const void* in1[1] = {src + (static_cast<size_t>(offset) * element_bytes)};
            void* out1[1] = {dst + (written * element_bytes)};
            const infr_status status = copy->fn(in1, out1, run, nullptr);
            if (status != INFR_OK) {
                return status;
            }
            written += run;
            if (!advance_odometer(idx, out_dims, in_delta, rank - 1U, &offset)) {
                break;
            }
        }
        return INFR_OK;
    }

    const size_t mark = infr_workspace_mark(workspace);
    void* scratch_raw = nullptr;
    infr_status status = infr_workspace_alloc(workspace, total * element_bytes, alignof(float), &scratch_raw);
    if (status != INFR_OK) {
        (void)infr_workspace_release(workspace, mark);
        return status;
    }
    auto* scratch = static_cast<unsigned char*>(scratch_raw);
    {
        uint32_t idx[INFR_TENSOR_MAX_RANK] = {0U, 0U, 0U, 0U};
        ptrdiff_t offset = base;
        for (size_t p = 0U; p < total; ++p) {
            for (size_t b = 0U; b < element_bytes; ++b) {
                scratch[(p * element_bytes) + b] = src[(static_cast<size_t>(offset) * element_bytes) + b];
            }
            (void)advance_odometer(idx, out_dims, in_delta, rank, &offset);
        }
    }
    const void* in1[1] = {scratch};
    void* out1[1] = {dst};
    status = copy->fn(in1, out1, static_cast<uint32_t>(total), nullptr);
    (void)infr_workspace_release(workspace, mark);
    return status;
}

} // namespace infr_detail
