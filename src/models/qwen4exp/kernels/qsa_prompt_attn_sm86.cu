// src/models/qwen4exp/kernels/qsa_prompt_attn_sm86.cu - the v3 prompt attention on sm_86.
//
// qsa_prompt_attn.cu decodes NVFP4 rows with cvt.rn.f16x2.e2m1x2 and E4M3 scales with cvt.rn.f16x2.e4m3x2, both of
// which exist only on sm_89+ (Ada) and above; its v3 body also stages tiles with cp.async into a repacked layout that
// assumes the same fragment shapes.  On sm_86 both entry points refuse, which is the documented signal for the caller
// (include/basalt/models/qwen4exp/kernels/qsa_prompt_attn.hpp: "Returns false (nothing launched) ... the caller then
// uses the old kernel").  prefill/qsa.cpp then runs qsa_prompt_attn_union (BF16 or FP16 rows, in model_qwen4exp_kernels)
// and, when that declines too, qsa_decode_attn_batch 32 queries at a time - the same FP32 attention arithmetic
// qsa_decode_attn_batch uses at decode, just slower.
#include "basalt/models/qwen4exp/kernels/qsa_prompt_attn.hpp"

#include <cstdint>

namespace basalt::kernels {

bool qsa_prompt_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream) {
    (void) q;
    (void) pools;
    (void) ids;
    (void) steps;
    (void) cap;
    (void) s;
    (void) attn;
    (void) n_q;
    (void) stream;
    return false;
}

bool qsa_prompt_attn_gated(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, const float* q_full, uint16_t* out16, int64_t n_q,
                           void* stream) {
    (void) q;
    (void) pools;
    (void) ids;
    (void) steps;
    (void) cap;
    (void) s;
    (void) q_full;
    (void) out16;
    (void) n_q;
    (void) stream;
    return false;
}

}  // namespace basalt::kernels
