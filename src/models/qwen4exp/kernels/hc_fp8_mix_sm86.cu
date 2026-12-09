// src/models/qwen4exp/kernels/hc_fp8_mix_sm86.cu - the hyper-connection read's FP8 block-scaled form on sm_86.
//
// Ampere has no block-scaled FP8 tensor core (mma with .block_scale / .kind::mxf8f6f4 exists on sm_120 only), so this
// build cannot run NInfer's FP8 mix chain.  The library's contract is a cache: hc_fp8_mix_has() answers whether a
// matrix has a registered FP8 copy, and every caller falls back to the BF16 / int8-row read (hc_fused.cuh) when it
// answers false.  So on sm_86 registering is a no-op and the answer is always "no": the common path runs, and a pack
// whose hyper-connection matrices exist ONLY as FP8 rows (hc_fp8) fails at the loader's own check with a message,
// rather than running a wrong product.
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"

#include <cstdint>

namespace basalt::kernels {

void hc_fp8_mix_register(const void* w, const std::uint8_t* codes, const std::uint16_t* scales) {
    (void) w;
    (void) codes;
    (void) scales;
}

bool hc_fp8_mix_has(const void* w) {
    (void) w;
    return false;
}

bool hc_fp8_mix_read(const HcFusedArgs& a, void* stream) {
    (void) a;
    (void) stream;
    return false;
}

}  // namespace basalt::kernels
