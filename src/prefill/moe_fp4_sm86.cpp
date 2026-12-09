// src/prefill/moe_fp4_sm86.cpp - the NVFP4 expert path on sm_86: sized and refused, never silently run.
//
// moe_fp4's kernels are block-scaled FP4 mma (mxf4nvf4), TMA pipelines and sm_90 bulk copies; Ampere has none of
// them.  The sizing helpers keep their arithmetic (they only describe the buffers, which the sm_86 path never fills),
// tma_fits() answers false, and the entry points that would compute refuse with a message.  A pack whose experts are
// NVFP4 (moe_fp4) therefore stops at its first product instead of producing rows from an unset buffer; the IQ4_XS /
// MMQ packs never reach here (expert_mmq.cpp takes the MMQ route, tma_fits() false).
#include "basalt/prefill/moe_fp4.hpp"

#include "basalt/log.hpp"

#include <cstdlib>

namespace basalt::prefill::fp4 {
namespace {

[[noreturn]] void refuse(const char* what) {
    basalt::log::error("basalt", "%s: NVFP4 needs block-scaled FP4 tensor cores (sm_120); this sm_86 build refuses", what);
    std::abort();
}

}  // namespace

size_t a4_bytes(int64_t rows, int64_t cols, int experts) {
    if (rows <= 0 || cols <= 0 || experts <= 0) return 0;
    return (size_t) token_bytes(rows, cols) * (size_t) experts;
}

size_t scale_count(int64_t rows, int experts) {
    return rows > 0 && experts > 0 ? (size_t) rows * (size_t) experts : 0;
}

size_t token_bytes(int64_t tokens, int64_t cols) {
    if (tokens <= 0 || cols <= 0) return 0;
    return (size_t) tokens * (size_t) (cols / 2 + cols / 16);
}

void plan_blocks(const int32_t* bounds, int n, int32_t* tile_off, int32_t* blk_off, void* stream, int32_t* blk_gate) {
    (void) bounds; (void) stream;
    for (int i = 0; i <= n; ++i) {
        if (tile_off != nullptr) tile_off[i] = 0;
        if (blk_off != nullptr) blk_off[i] = 0;
        if (blk_gate != nullptr) blk_gate[i] = 0;
    }
}

void quantize_tokens(const float* x, int64_t tokens, int64_t cols, int64_t ld, void* a4, float* gs, void* stream,
                     bool two) {
    // the planes are only read by the refused products; the caller still allocates them, so leave them unwritten
    (void) x; (void) tokens; (void) cols; (void) ld; (void) a4; (void) gs; (void) stream; (void) two;
    static bool warned = false;
    if (!warned) {
        warned = true;
        basalt::log::warn("basalt", "fp4::quantize_tokens on sm_86: NVFP4 planes are not produced (the products refuse)");
    }
}

void quantize_tokens_f16(const uint16_t* x, int64_t tokens, int64_t cols, int64_t ld, void* a4, float* gs, void* stream) {
    (void) x; (void) tokens; (void) cols; (void) ld; (void) a4; (void) gs; (void) stream;
    static bool warned = false;
    if (!warned) {
        warned = true;
        basalt::log::warn("basalt", "fp4::quantize_tokens_f16 on sm_86: NVFP4 planes are not produced (the products refuse)");
    }
}

int run_group(const Group& g, int64_t row_cap, void* stream) {
    (void) g; (void) row_cap; (void) stream;
    refuse("fp4::run_group");
}

bool tma_fits(int n_embd, int ff) {
    (void) n_embd; (void) ff;
    return false;
}

void run_batch(const Batch& b, void* stream) {
    (void) b; (void) stream;
    refuse("fp4::run_batch");
}

void warm() {}

}  // namespace basalt::prefill::fp4
