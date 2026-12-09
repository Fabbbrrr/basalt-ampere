// src/prefill/sm86_unavailable.cpp - the placeholder TU of the prefill libraries whose kernels need sm_120
// (FP8 block-scaled, NVFP4, MXFP8, Q8-TMA).  On sm_86 those targets carry no code: if a caller on the sm_86 path
// needed one of their symbols, the link would fail loudly rather than run a wrong product.
namespace basalt::prefill::detail {
constexpr int kSm86Unavailable[] = {0};
}
