// src/kernels/cuda/window_gemm_sm86.cu - the decode window's weight products on sm_86: refused, not emulated.
//
// window_gemm's kernels are FP8 E4M3 (mma m16n8k16 e4m3, sm_89) and NVFP4 (cvt.bf16x2.e2m1x2, mul.bf16x2, sm_90/120),
// with sm_90 PDL launches.  Ampere has none of those instructions, and there is no sm_86 instantiation of the kernels
// that would produce the documented bits, so every product stops with a message.  The Qwen3.8 engine this branch runs
// does not call in here (its decode reads go through hc_fused / dense_sk / native_mmvq); a model family that does
// (dense, gemma4, inkling2) is not runnable on sm_86.
#include "basalt/kernels/window_gemm.hpp"

#include "basalt/log.hpp"

#include <cstdlib>

namespace basalt::kernels::wgemm {
namespace {

[[noreturn]] void refuse(const char* what) {
    basalt::log::error("basalt", "%s: the decode window products need sm_89/sm_90 instructions; this sm_86 build refuses",
                       what);
    std::abort();
}

}  // namespace

void q8_planes(const void* blocks, int64_t rows, int64_t K, void* planes, void* stream) {
    (void) blocks; (void) rows; (void) K; (void) planes; (void) stream;
    refuse("wgemm::q8_planes");
}

std::size_t act_bytes(int64_t K) { return (std::size_t) kRows * K * sizeof(std::uint16_t); }

void pack(const float* x, int64_t ld_x, int64_t K, int T, void* act, void* stream) {
    (void) x; (void) ld_x; (void) K; (void) T; (void) act; (void) stream;
    refuse("wgemm::pack");
}
void norm_pack(const float* x, const float* w, float eps, int64_t K, int T, void* act, float* xn, void* stream) {
    (void) x; (void) w; (void) eps; (void) K; (void) T; (void) act; (void) xn; (void) stream;
    refuse("wgemm::norm_pack");
}
void norm_pack(const uint16_t* x, const float* w, float eps, int64_t K, int T, void* act, float* xn, void* stream) {
    (void) x; (void) w; (void) eps; (void) K; (void) T; (void) act; (void) xn; (void) stream;
    refuse("wgemm::norm_pack");
}

void plan_device(int device) { (void) device; }

void workspace_need(const Call& c, std::size_t& partial_floats, std::size_t& tickets) {
    (void) c;
    partial_floats = 0;
    tickets = 0;
}

void gemm(const Call& c, const void* act, int T, const Workspace& ws, void* stream) {
    (void) c; (void) act; (void) T; (void) ws; (void) stream;
    refuse("wgemm::gemm");
}

int k_chunk(Format f) {
    (void) f;
    return 128;
}

}  // namespace basalt::kernels::wgemm
