// src/kernels/cuda/fp8_gemm_sm86.cu - row-scaled E4M3 W8A8 on sm_86: not available, and refused loudly.
//
// NInfer's fp8_a8 kernels are TMA + block-scaled FP8 mma (sm_90 / sm_120); Ampere has neither an FP8 tensor core nor
// TMA.  There is no sm_86 form of these entry points that would produce the documented arithmetic, so every call stops
// with a message instead of returning an empty or wrong result.  The Qwen3.8 prompt path only reaches them when the
// pack's hyper-connection matrices are stored as FP8 rows (`fp8_scales != nullptr`, prefill/layer.cpp:63); packs with
// BF16 tensors or dense_i8 copies (the IQ4_XS packs) take the BF16 / int8 routes and never call in here.
#include "basalt/kernels/fp8_gemm.hpp"

#include "basalt/log.hpp"

#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
namespace {

[[noreturn]] void refuse(const char* what) {
    basalt::log::error("basalt", "%s: FP8 W8A8 needs an FP8 tensor core (sm_90/sm_120); this sm_86 build refuses", what);
    std::abort();
}

}  // namespace

void fp8_a8_quantize_bf16(const std::uint16_t* x, int k, int tokens, std::uint8_t* codes, float* scales, void* stream) {
    (void) x; (void) k; (void) tokens; (void) codes; (void) scales; (void) stream;
    refuse("fp8_a8_quantize_bf16");
}
void fp8_a8_quantize_f32(const float* x, int k, int tokens, std::uint8_t* codes, float* scales, void* stream) {
    (void) x; (void) k; (void) tokens; (void) codes; (void) scales; (void) stream;
    refuse("fp8_a8_quantize_f32");
}
void fp8_a8_gemm_bf16(const Fp8A8Gemm& g, std::uint16_t* y, void* stream) {
    (void) g; (void) y; (void) stream;
    refuse("fp8_a8_gemm_bf16");
}
void fp8_a8_gemm_f32(const Fp8A8Gemm& g, float* y, void* stream) {
    (void) g; (void) y; (void) stream;
    refuse("fp8_a8_gemm_f32");
}
void fp8_a8_swiglu_bf16(const Fp8A8Gemm& g, std::uint16_t* y, void* stream) {
    (void) g; (void) y; (void) stream;
    refuse("fp8_a8_swiglu_bf16");
}
void fp8_a8_shared_down_f32(const Fp8A8Gemm& g, const float* beta, const float* routed, float* y, void* stream) {
    (void) g; (void) beta; (void) routed; (void) y; (void) stream;
    refuse("fp8_a8_shared_down_f32");
}

}  // namespace basalt::kernels
