// src/prefill/i8_gemm_sm86.cu - prefill::i8 on sm_86 (Ampere): the same public contract as i8_gemm.cu, without the
// TMA / mbarrier / sm_90 pipeline.  Ampere has the int8 tensor cores (mma.sync m16n8k32) but no TMA, so the tile
// schedule is replaced by two routes that keep the documented arithmetic exactly:
//
//   * <= kGemvMaxT tokens: the warp-per-row dp4a kernel (the same code as i8_gemm.cu), exact int32 dots, the row_ids map.
//   * more tokens: cuBLAS's int8 tensor-core GEMM to an int32 product (integer sums are exact and order-free), then the
//     epilogue kernel: (float) sum * s_token * s_row, the same two roundings as i8_value in i8_gemm.cu.
//
// The bits therefore do not depend on the token count or on the route, as include/basalt/prefill/i8_gemm.hpp promises.
// Selected by cmake/target_arch.cmake: builds below compute capability 12.0 compile this file instead of i8_gemm.cu.
#include "basalt/prefill/i8_gemm.hpp"
#include "basalt/prefill/i8_rows.cuh"
#include "basalt/log.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <mutex>

namespace basalt::prefill::i8 {
namespace {

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "i8 gemm (sm_86): %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// ---- planes -----------------------------------------------------------------------------------------------------

size_t scale_off(int64_t rows, int64_t cols) { return ((size_t) rows * (size_t) cols + 15) & ~(size_t) 15; }

// ---- quantization (i8_rows.cuh's arithmetic, as i8_gemm.cu) -------------------------------------------------------

template <class T> __device__ __forceinline__ float4 load4(const T* p);
template <> __device__ __forceinline__ float4 load4<float>(const float* p) { return *reinterpret_cast<const float4*>(p); }
template <> __device__ __forceinline__ float4 load4<__half>(const __half* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x)), b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
}
template <> __device__ __forceinline__ float4 load4<__nv_bfloat16>(const __nv_bfloat16* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
}
constexpr int QT = 256;
template <class T>
__global__ void __launch_bounds__(QT) quantize_kernel(const T* __restrict__ x, int64_t cols, int64_t ld,
                                                      int8_t* __restrict__ codes, float* __restrict__ scales) {
    __shared__ float red[QT / 32];
    const int64_t r = blockIdx.x;
    const T* xr = x + r * ld;
    float amax = 0.0f;
    for (int64_t c = threadIdx.x * 4; c < cols; c += QT * 4) {
        const float4 v = load4<T>(xr + c);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    amax = block_amax<QT>(amax, red);
    const float s = row_scale(amax), inv = row_inv(amax);
    for (int64_t c = threadIdx.x * 4; c < cols; c += QT * 4) {
        const float4 v = load4<T>(xr + c);
        codes4(codes + r * cols + c, v.x, v.y, v.z, v.w, inv);
    }
    if (threadIdx.x == 0) scales[r] = s;
}

// ---- the few-token form: one warp per weight row (i8_gemm.cu's gemv_kernel) ---------------------------------------

constexpr int GV_WARPS = 8;
struct GSeg {
    const float* scale;
    void* dst;
    int64_t ld;
    int rows;
    const int32_t* ids;   // the row map, or null
    const int8_t* w;
};
struct GArgs {
    GSeg seg[kMaxSegments];
    const float* a_scale;
    int nseg, ntok, epi;
};
template <int T>
__global__ void __launch_bounds__(GV_WARPS * 32) gemv_kernel(const GArgs p, const void* __restrict__ act, int64_t K) {
    const int lane = threadIdx.x & 31;
    int64_t row = (int64_t) blockIdx.x * GV_WARPS + (threadIdx.x >> 5);
    int si = 0;
    while (si + 1 < p.nseg && row >= p.seg[si].rows) { row -= p.seg[si].rows; ++si; }
    const GSeg sg = p.seg[si];
    if (row >= sg.rows) return;
    const int64_t wrow = sg.ids != nullptr ? (int64_t) max(__ldg(sg.ids + row), 0) : row;
    const int8_t* wr = sg.w + wrow * K;
    const int8_t* a = static_cast<const int8_t*>(act);
    int sum[T];
#pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = 0;
    for (int64_t off = lane * 16; off < K; off += 512) {
        const int4 wv = __ldg(reinterpret_cast<const int4*>(wr + off));
#pragma unroll
        for (int t = 0; t < T; ++t)
            if (t < p.ntok) {
                const int4 av = __ldg(reinterpret_cast<const int4*>(a + (int64_t) t * K + off));
                sum[t] = __dp4a(wv.x, av.x, sum[t]);
                sum[t] = __dp4a(wv.y, av.y, sum[t]);
                sum[t] = __dp4a(wv.z, av.z, sum[t]);
                sum[t] = __dp4a(wv.w, av.w, sum[t]);
            }
    }
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum[t] += __shfl_xor_sync(0xffffffffu, sum[t], o);
    if (lane < T && lane < p.ntok) {
        int s = sum[0];
#pragma unroll
        for (int t = 1; t < T; ++t) if (lane == t) s = sum[t];
        const float v = __fmul_rn(__fmul_rn((float) s, p.a_scale[lane]), sg.scale[wrow]);
        if (p.epi == (int) Epilogue::StoreBF16) {
            static_cast<__nv_bfloat16*>(sg.dst)[(int64_t) lane * sg.ld + row] = __float2bfloat16_rn(v);
        } else {
            float* o = static_cast<float*>(sg.dst) + (int64_t) lane * sg.ld + row;
            *o = p.epi == (int) Epilogue::Add ? __fadd_rn(*o, v) : v;
        }
    }
}

// ---- the epilogue of a cuBLAS product: i8_value's two roundings, then the store form ------------------------------

__global__ void epilogue_kernel(const int* __restrict__ sums, int64_t ntok, int rows, const float* __restrict__ a_scale,
                                const float* __restrict__ w_scale, void* __restrict__ dst, int64_t ld, int epi) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ntok * rows) return;
    const int64_t tk = i / rows;
    const int r = (int) (i - tk * rows);
    const float v = __fmul_rn(__fmul_rn((float) sums[i], a_scale[tk]), w_scale[r]);
    if (epi == (int) Epilogue::StoreBF16) {
        static_cast<__nv_bfloat16*>(dst)[tk * ld + r] = __float2bfloat16_rn(v);
        return;
    }
    float* o = static_cast<float*>(dst) + tk * ld + r;
    *o = epi == (int) Epilogue::Add ? __fadd_rn(*o, v) : v;
}

// ---- cuBLAS int8 product with one shared scratch buffer ----------------------------------------------------------

std::mutex g_mu;
cublasHandle_t g_h = nullptr;
int* g_sums = nullptr;
size_t g_sums_cap = 0;

void cublas_ck(cublasStatus_t st, const char* what) {
    if (st == CUBLAS_STATUS_SUCCESS) return;
    basalt::log::error("basalt", "i8 gemm (sm_86): %s: cublas status %d", what, (int) st);
    std::exit(1);
}

// out[token][row] (rows contiguous per token) = W[row] . A[token], exact int32
void gemm_int8(const int8_t* w, int64_t rows, int64_t k, const int8_t* act, int64_t tokens, int* out, cudaStream_t stream) {
    cublas_ck(cublasSetStream(g_h, stream), "set stream");
    const int32_t alpha = 1, beta = 0;
    // row-major W [rows][k] is column-major (k x rows), so C^T (rows x tokens) = W^T * A with A taken as (k x tokens)
    cublas_ck(cublasGemmEx(g_h, CUBLAS_OP_T, CUBLAS_OP_N, (int) rows, (int) tokens, (int) k, &alpha, w, CUDA_R_8I, (int) k,
                           act, CUDA_R_8I, (int) k, &beta, out, CUDA_R_32I, (int) rows, CUBLAS_COMPUTE_32I,
                           CUBLAS_GEMM_DEFAULT_TENSOR_OP),
              "int8 gemm");
}

bool ensure_sums(size_t elems) {
    if (g_sums_cap >= elems) return true;
    if (g_sums != nullptr) cudaFree(g_sums);
    g_sums = nullptr;
    g_sums_cap = 0;
    if (cudaMalloc((void**) &g_sums, elems * sizeof(int)) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    g_sums_cap = elems;
    return true;
}

void gemm_segmented_sm86(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t tokens, Epilogue epi,
                         void* stream) {
    const cudaStream_t st = (cudaStream_t) stream;
    const float* a_scale = plane_scales(const_cast<void*>(act), tokens, w_cols);
    std::lock_guard<std::mutex> lock(g_mu);
    if (g_h == nullptr) cublas_ck(cublasCreate(&g_h), "create");
    constexpr int64_t kChunk = 1024;   // tokens per launch: bounds the int32 scratch
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        const float* w_scale = s.scales != nullptr ? s.scales : plane_scales(const_cast<void*>(s.w), s.rows, w_cols);
        for (int64_t t0 = 0; t0 < tokens; t0 += kChunk) {
            const int64_t nt = std::min<int64_t>(kChunk, tokens - t0);
            if (!ensure_sums((size_t) (nt * s.rows))) {
                basalt::log::error("basalt", "i8 gemm (sm_86): no VRAM for the %lld x %lld int32 product", (long long) nt,
                                   (long long) s.rows);
                std::exit(1);
            }
            gemm_int8(static_cast<const int8_t*>(s.w), s.rows, w_cols,
                      static_cast<const int8_t*>(act) + t0 * w_cols, nt, g_sums, st);
            const int64_t n = nt * s.rows;
            void* dst = (epi == Epilogue::StoreBF16)
                            ? (void*) (static_cast<__nv_bfloat16*>(s.dst) + t0 * s.ld_dst)
                            : (void*) (static_cast<float*>(s.dst) + t0 * s.ld_dst);
            epilogue_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(g_sums, nt, (int) s.rows, a_scale + t0, w_scale,
                                                                         dst, s.ld_dst, (int) epi);
            ck("epilogue");
        }
    }
}

void check(const Segment* seg, int nseg, int64_t w_cols) {
    if (nseg < 1 || nseg > kMaxSegments || w_cols % 16 != 0) {
        basalt::log::error("basalt", "i8 gemm (sm_86): %d segments of %lld columns", nseg, (long long) w_cols);
        std::exit(1);
    }
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        if (s.rows <= 0 || ((uintptr_t) s.w & 15) != 0 || ((uintptr_t) s.dst & 7) != 0 || s.ld_dst % 2 != 0 ||
            s.ld_dst < s.rows) {
            basalt::log::error("basalt", "i8 gemm (sm_86): segment %d: [%lld x %lld] matrix, ld %lld", i, (long long) s.rows,
                               (long long) w_cols, (long long) s.ld_dst);
            std::exit(1);
        }
    }
}

}  // namespace

size_t plane_bytes(int64_t rows, int64_t cols) { return scale_off(rows, cols) + (size_t) rows * sizeof(float); }
float* plane_scales(void* plane, int64_t rows, int64_t cols) {
    return reinterpret_cast<float*>(static_cast<uint8_t*>(plane) + scale_off(rows, cols));
}

void quantize_into(const void* x, In in, int64_t rows, int64_t cols, int64_t ld, int8_t* codes, float* sc, void* stream) {
    if (rows <= 0) return;
    if (cols % 4 != 0 || ld % 4 != 0) {
        basalt::log::error("basalt", "i8 gemm: rows of %lld values (ld %lld)", (long long) cols, (long long) ld);
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    const unsigned grid = (unsigned) rows;
    if (in == In::F32)
        quantize_kernel<float><<<grid, QT, 0, s>>>(static_cast<const float*>(x), cols, ld, codes, sc);
    else if (in == In::F16)
        quantize_kernel<__half><<<grid, QT, 0, s>>>(static_cast<const __half*>(x), cols, ld, codes, sc);
    else
        quantize_kernel<__nv_bfloat16><<<grid, QT, 0, s>>>(static_cast<const __nv_bfloat16*>(x), cols, ld, codes, sc);
    ck("quantize");
}

void quantize(const void* x, In in, int64_t rows, int64_t cols, int64_t ld, void* plane, void* stream) {
    quantize_into(x, in, rows, cols, ld, static_cast<int8_t*>(plane), plane_scales(plane, rows, cols), stream);
}

Route route(const Segment* seg, int nseg, int64_t w_cols, int64_t tokens, Epilogue epi, size_t ws_bytes) {
    (void) seg; (void) w_cols; (void) epi; (void) ws_bytes;
    Route r;
    if (tokens > kGemvMaxT) { r.bt = 64; r.br = 64; r.splits = 1; }
    (void) nseg;
    return r;
}

void gemv_segmented(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t tokens, Epilogue epi, void* stream) {
    if (tokens <= 0 || nseg < 1) return;
    if (tokens > kGemvMaxT) {
        basalt::log::error("basalt", "i8 gemv: %lld tokens", (long long) tokens);
        std::exit(1);
    }
    check(seg, nseg, w_cols);
    GArgs p{};
    int64_t rows = 0;
    for (int i = 0; i < nseg; ++i) {
        const Segment& s = seg[i];
        p.seg[i] = {s.scales != nullptr ? s.scales : plane_scales(const_cast<void*>(s.w), s.rows, w_cols), s.dst, s.ld_dst,
                    (int) s.rows, s.row_ids, static_cast<const int8_t*>(s.w)};
        rows += s.rows;
    }
    p.a_scale = plane_scales(const_cast<void*>(act), tokens, w_cols);
    p.nseg = nseg;
    p.ntok = (int) tokens;
    p.epi = (int) epi;
    const unsigned grid = (unsigned) ((rows + GV_WARPS - 1) / GV_WARPS);
    const cudaStream_t st = (cudaStream_t) stream;
    switch (tokens) {
    case 1: gemv_kernel<1><<<grid, GV_WARPS * 32, 0, st>>>(p, act, w_cols); break;
    case 2: gemv_kernel<2><<<grid, GV_WARPS * 32, 0, st>>>(p, act, w_cols); break;
    case 3: case 4: gemv_kernel<4><<<grid, GV_WARPS * 32, 0, st>>>(p, act, w_cols); break;
    default: gemv_kernel<8><<<grid, GV_WARPS * 32, 0, st>>>(p, act, w_cols); break;
    }
    ck("gemv");
}

void gemm_segmented(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t tokens, Epilogue epi, void* stream,
                    void* ws, size_t ws_bytes) {
    if (tokens <= 0 || nseg < 1) return;
    (void) ws; (void) ws_bytes;   // no split-K: the int32 sums are exact in one pass
    check(seg, nseg, w_cols);
    if (tokens <= kGemvMaxT) {
        gemv_segmented(seg, nseg, w_cols, act, tokens, epi, stream);
        return;
    }
    for (int i = 0; i < nseg; ++i)
        if (seg[i].row_ids != nullptr) {
            basalt::log::error("basalt", "i8 gemm (sm_86): a row map needs at most %d tokens", kGemvMaxT);
            std::exit(1);
        }
    gemm_segmented_sm86(seg, nseg, w_cols, act, tokens, epi, stream);
}

void gemm(const void* w, int64_t w_rows, int64_t w_cols, const void* act, int64_t tokens, float* dst, int64_t ld_dst,
          Epilogue epi, void* stream) {
    const Segment s{w, w_rows, dst, ld_dst, nullptr};
    gemm_segmented(&s, 1, w_cols, act, tokens, epi, stream, nullptr, 0);
}

}  // namespace basalt::prefill::i8
