# ampere-mainline: the sm_86 port onto current upstream

Work log for the branch `ampere-mainline` of Fabbbrrr/basalt-ampere, based on jesdga95/basalt `main`
(`037047cb9`, the v2-era tree that is Blackwell-only: `cmake/target_arch.cmake` accepts 12.0/12.1 only and
`include/basalt/core/cuda_cc.hpp` builds every card check around one capability).

Target: build and run on 2x RTX 3090 (sm_86) on lai, keeping the Blackwell path untouched.

Every figure here is measured on lai: CUDA 13.4.59, MSVC 19.44, Ninja, `-DCMAKE_CUDA_ARCHITECTURES=86
-DBASALT_MODELS=qwen4exp -DCMAKE_BUILD_TYPE=Release`, `-j 4` (a GPU benchmark owned the CPU while this was
written). Nothing here is a run on a GPU - see "Not attempted".

## 1. The architecture gate (fixed, `3d6f9d9fc`)

- `cmake/target_arch.cmake:27` accepted only `120|121`; now `86|120|121`.
- `BASALT_CUDA_ARCH_A` (`cmake/target_arch.cmake:33`) is the architecture-**specific** target (`120a-real`)
  used by the FP4 / block-scaled mma kernels (`CMakeLists.txt:965,2594,2617,2636,...`,
  `src/models/qwen4exp/qwen4exp.cmake:69,74`). Ampere has no `a` variant, so for 86 it is plain `86`.
  That change alone does not make those kernels valid for sm_86: they fail at ptxas, see section 3.
- `include/basalt/core/cuda_cc.hpp:21` (`cuda_cc_is_ours`) already compares against `kCudaCC`, which is
  `BASALT_CUDA_CC` from the build. Every other card check routes through it (`src/core/device.cu:277`,
  `src/program/gpu_select.cpp:177-185`, `src/models/qwen4exp/load/qfn_run.cpp:180`,
  `src/models/qwen4exp/kernels/hc_fused.cu:1681`), so nothing else spells "12.0" and sm_86 is accepted once
  the build is for 86. Only the comments needed updating.

Measured: configure succeeds and prints `basalt: x86-64, AVX2 / AVX-512 CPU kernels; CUDA arch 86`,
`basalt: models qwen4exp`; the build starts.

## 2. First real build: 444 targets, died after 52

`BUILD_EXIT 1` with three failed CUDA objects:

- `dense_ops.cu(402)`: `__cluster_dims__ is not supported for this GPU architecture`;
  `dense_ops.cu(490)`: `namespace "cooperative_groups" has no member "cluster_group"` / `"this_cluster"`.
- `gdn_window.cu`: 19 host-side errors - `identifier "rec_kernel" is undefined` (850), `rec_seg_kernel`
  (852), `rec_tree32_kernel` (867,870), `gates_kernel` (899-901), `seg_conv_kernel` /
  `rec_split_seg_kernel` (920-923). The guard at `gdn_window.cu:201` tested `defined(__CUDA_ARCH__) &&
  __CUDA_ARCH__ < 900`, and the host pass does not answer that the way the device pass does; on top of that
  the guard wrapped three plain-block kernels that never needed it.
- `gdn_prompt.cu` (ptxas): `Feature '.op_restrict' requires .target sm_90`, `Modifier '.mbarrier_init'`,
  `Feature '.cluster scope'`, `Feature 'mbarrier.try_wait.parity'`.

## 3. What was changed for sm_86 (this commit; compiles, unverified on hardware)

- **dense_ops gdn_gating_proj** (`dense_ops.cu:398-510`): Blackwell splits K over a cluster of 8 blocks
  (`GP_S = 8`) and sums the partials through distributed shared memory. On sm_86 `GP_S = 1`: one block
  holds the whole K, its partial sums are the complete dot product, and the `cluster.sync()` /
  `map_shared_rank` block is compiled out. **Numerics differ from Blackwell**: eight partial sums added in
  rank order versus one accumulator running the whole K. Both are FP32 and deterministic; they are not
  bit-identical.
- **gdn_window**: `gdn_window.cu:201` now switches on `BASALT_CUDA_CC < 900`, so host and device passes
  agree; the guard closes after the last cluster kernel (`rec_seg_kernel`) instead of wrapping
  `seg_conv_kernel`, `rec_split_seg_kernel` and `gates_kernel`. `dec_gdn_rec` calls `dec_gdn_rec_split` on
  sm_86, which `include/basalt/kernels/gdn_window.hpp` documents as "the same bits as dec_gdn_rec".
  `dec_gdn_rec_seg` refuses on sm_86 with a message: its one-launch form is the cluster kernel and its
  three-launch form needs a gates buffer this entry point is not given. **Open item**: the verify path
  (`src/models/qwen4exp/decode/verify/record_gdn.cpp:93`) calls it, so that path must move to
  `dec_gdn_gates` + `dec_gdn_rec_seg_split` before the engine can run.
- **gdn_prompt**: three sm_90-only instruction forms got an sm_80 form:
  `mbarrier.try_wait.parity` → `mbarrier.test_wait.parity` (`gdn_prompt.cu:292`),
  `cp.async.mbarrier.arrive.noinc` → `cp.async.commit_group` + `cp.async.wait_group 0` + plain
  `mbarrier.arrive` (`gdn_prompt.cu:305`), `fence.mbarrier_init.release.cluster` → `__syncwarp()`
  (`gdn_prompt.cu:491`, justified by the drain above).
  **This changes pipeline behaviour**: stage copies no longer overlap the consumer. The data seen is the
  same; the prefill is slower. It compiles for sm_86 and its correctness is unverified until it runs.
- **mmq_common.cuh:77-88**: the PDL helpers tested `!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900`,
  which is true in the host pass too, so `cudaGridDependencySynchronize` was still emitted for the device
  and ptxas rejected `griddepcontrol`. Now `defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900`. Same latent
  pattern still sits in `dec_moe.cuh:1464,1722` and `dec_moe_host.cuh:410` - not touched.

Measured after these: `gdn_prompt.cu`, `dense_ops.cu` and `gdn_window.cu` all compile for sm_86 (they are
absent from the error list of the next build).

## 4. Where the build stops now

`cmake --build build-mainline -j 4` → `ninja: build stopped: subcommand failed`, `BUILD_EXIT 255`, 349
targets in that pass with four failed objects, all of them the FP8 / NVFP4 / TMA family:

- `model_qwen4exp_hc_fp8_mix` (`src/models/qwen4exp/kernels/hc_fp8_mix.cu`):
  `Instruction 'mma with block scale' not supported on .target 'sm_86'`,
  `Feature '.kind::mxf8f6f4' not supported`, `Feature '.block_scale' not supported`, plus
  `griddepcontrol` from `include/basalt/kernels/fp8_tma/common.cuh:358-362`, which calls
  `cudaTriggerProgrammaticLaunchCompletion` / `cudaGridDependencySynchronize` with no arch guard.
- `fp8_tma` (`src/kernels/cuda/fp8_gemm.cu`), `prefill_i8` (`src/prefill/i8_gemm.cu`),
  `model_qwen4exp_prompt_attn` (`qsa_prompt_attn.cu`) - same family.

That is the real boundary of the port so far: the block-scaled FP8/FP4 tensor-core path has no sm_86
equivalent, and the sm_86 build must not build those libraries at all.

### Next (in order)

1. `src/models/qwen4exp/qwen4exp.cmake:69,74` and the `BASALT_CUDA_ARCH_A` targets in `CMakeLists.txt`: build
   them only when `BASALT_CUDA_CC >= 120`. Then find every symbol the engine links from them and give sm_86
   either the `hc_fused` BF16 path or a loud refusal - do not stub.
2. `dec_gdn_rec_seg` on sm_86: route the verify path through `dec_gdn_gates` + `dec_gdn_rec_seg_split`.
3. `fp8_tma/common.cuh:358-362`: arch-guard the two PDL intrinsics (same bug as the mmq fix).
4. Runtime: model load, `dec_gdn_rec_split` and the prompt chunk pipeline against the v2 pack
   `F:\Basalt\models\Qwen3.8-FN-UD-IQ4_XS.basalt` on one card, on port 8090. Not started - the cards were
   busy.

## Not attempted

- No GPU run, no model load, no serve. A benchmark owned both cards for the whole session.
- No attempt to make sm_86 bit-identical to Blackwell where the hardware cannot be: the dense_ops K-split
  and the gdn_prompt pipeline above are the two places numerics or scheduling genuinely change, and both
  are written down rather than papered over.
- The FP4 / block-scaled mma path is not ported and is not claimed to work.
- Nothing was pushed to jesdga95/basalt; `ampere-3090` was not touched.

## 5. Complete build (this pass)

`cmake --build build-mainline -j 8` now runs to the end: `EXIT=0`, every target links, `bin/basalt.exe` is produced.
The four original failures and every later one came from one family - sm_90/sm_120-only instructions in TUs that are
built for sm_86. Each is handled by selecting an existing non-FP8/non-TMA path or by a documented refusal, never by an
emulation that would return different bits.

### Kernel paths chosen for sm_86 (behind `BASALT_CUDA_CC`, `src/models/qwen4exp/qwen4exp.cmake`, `CMakeLists.txt`)

- `model_qwen4exp_hc_fp8_mix` -> `hc_fp8_mix_sm86.cu`. Register is a no-op and `hc_fp8_mix_has()` is false, so every
  caller (`gr.cu:80`, `fused_gr.cu:68`, `hc_fused.cu:2128`, `prefill/draft_kv.cpp:51`) takes the BF16 / int8-row read.
  A pack whose hyper-connection matrices exist only as FP8 rows stops at the loader's own check.
- `model_qwen4exp_prompt_attn` -> `qsa_prompt_attn_sm86.cu`. Both entry points return false, the documented signal in
  `qsa_prompt_attn.hpp`; `prefill/qsa.cpp:262-283` then runs `qsa_prompt_attn_union` / `_union_bf16` and, failing that,
  `qsa_decode_attn_batch` 32 queries at a time.
- `fp8_tma` -> `fp8_gemm_sm86.cu`: all six `kernels::fp8_a8_*` entry points log and `abort()` (no FP8 tensor core).
- `prefill_i8` -> `i8_gemm_sm86.cu`: same public contract, two routes. `<= kGemvMaxT` tokens use the original
  warp-per-row dp4a kernel (incl. `row_ids`); more tokens use cuBLAS `CUBLAS_COMPUTE_32I` (exact int32, so order-free)
  plus an epilogue kernel that applies `(float)sum * s_token * s_row` in that order - `i8_value`'s two roundings. Bits
  therefore match `i8_gemm.cu`'s contract at any token count.
- `window_gemm` -> `window_gemm_sm86.cu`: `act_bytes`/`plan_device`/`workspace_need` answered, products `abort()`.
- `prefill_fp4` -> `moe_fp4_sm86.cpp`: sizing helpers keep their arithmetic, `tma_fits()==false`,
  `run_batch`/`run_group` refuse. `quantize_tokens*` are no-ops with one warning (their planes are only read by the
  refused products).
- `prefill_fp8`, `prefill_mxfp8`, `prefill_q8` -> empty TU (`sm86_unavailable.cpp`): no sm_86 caller needs their symbols.
- `prefill/kernels_body.inc`: the E4M3 `uq_mma` overload is compiled to nothing below 89; `gr_up_mix_f8` and
  `hc_read_f8` refuse at run time (an FP8 pack cannot run here).
- `hc8_gr.cu`: the down read is a 4-CTA cluster, so it is compiled out and `hc8_gr_read_multi` returns false on sm_86
  (`gr.cu` then takes its MMVF path). `hc_fused.cu`'s TMA/mbarrier primitives compile to nothing and
  `hc_fused_supported()` requires compute capability 9.0, so the unfused kernels run (the server log confirms
  "mid_chain: device not covered ... the unfused kernels run").
- `mmq_common.cuh:28`: the `__CUDA_ARCH__ < 890` `#error` is now `< 860`; the MMQ kernels are dp4a / int8-mma code
  that sm_86 runs.
- `verify_kernels.cu:495`, `attn_chain_kernel.cuh` (`pf_l2`, `bulk_w2s`, `pfence`, `hop_copy`), `attn_chain_bound.cuh`
  (`mkb_try`): the sm_90-only asm guarded; prefetches become no-ops (cache hints), barriers report arrived (their
  kernels are not launched below 9.0).
- `cmake/check_kernel_stack.cmake`: an archive with no CUDA objects no longer fails the stack-size codegen.

### GDN recurrence on sm_86 (the runtime work)

- `gdn_window.cu` `dec_gdn_rec` (sm_86 branch) now runs `dec_gdn_rec_split` **and** `dec_gdn_rec_norm` - the two
  launches the header documents; the previous pass called the split alone, which would have left `yq` unwritten. It
  validates its arguments and supplies a per-device raw-output scratch only if the caller passed none.
- `record_gdn.cpp`: `dec_gdn_rec_seg` is one cluster launch, so the verify lambda calls `dec_gdn_rec` there; the caller
  that passes no `a.o` now passes `v_.y_` so the split form has its raw-output buffer.

## 6. What runs on the hardware (measured)

Server: `bin/basalt.exe serve` on 127.0.0.1:8090, `Qwen3.8-FN-UD-IQ4_XS.basalt`, `gpu 0,1`, `gpu-mode split`,
ctx 262144, kv int8, spec 0. The shipping server on :8088 was told to unload and then stopped to free the cards.

- Weights load: `loaded 59.9 GiB 50.2s cuda0=21.7GiB cuda1=21.9GiB ram=16.3GiB`; `weights loaded, ctx=262144`.
- `/health` -> `loaded:true`, `model:basalt-qwen3.8-fn-ud-iq4_xs`.
- First completion **fails**: `verify batch: layer 0 never rang (unspecified launch failure)` on the first decode
  window, with `spec: 0` as well as `spec: 8`. Prefill itself reported `pp=65/0c` before the engine aborted, so the
  prompt path ran; the decode window faults in layer 0.
- No benchmark numbers: `ab_bench.py` needs a working decode, so none were taken. The baselines (ampere-3090
  535 prefill / 82.8 decode; Strata 1902 / 113.1) are untouched.

Grade of the numbers above: measured (server log and `/health`). The decode fault is **unknown** in cause - not
diagnosed past "unspecified launch failure at layer 0", and not claimed otherwise.

## 7. What is still refused on sm_86, and why

- NVFP4 experts (`prefill::fp4`), FP8 W8A8 (`kernels::fp8_a8_*`, `prefill::fp8`), MXFP8, the Q8 TMA GEMM, the decode
  window products (`wgemm`), the FP8/block-scaled hyper-connection read, the v3 prompt attention: the instructions
  (`mma ... .block_scale`, `.kind::mxf4nvf4`, `cvt.rn.f16x2.e2m1x2`, `cp.async.bulk.tensor`, `mbarrier.*`) do not
  exist on sm_86. All refuse loudly or fall back to a documented alternative; none emulate.
- Packs: the IQ4_XS pack runs; a pack whose dense / hyper-connection / expert matrices are FP8 or NVFP4 does not.
- Numerics still differ from Blackwell in the places the previous pass recorded (dense_ops K-split, gdn_prompt's
  serialised copies) and now also wherever the unfused mid-chain / GDN split path replaces a cluster kernel.

## 8. The decode fault: dense_tc selected on sm_86 (fixed, this pass)

The first decode window died with `verify batch: layer 0 never rang (unspecified launch failure)`. It was not a
sm_86 kernel miscompiling: it was a Blackwell kernel being *selected* on the 3090 and doing what its stub says.

**Where the fault was.** `compute-sanitizer --tool memcheck --target-processes all --launch-timeout 120` on a
one-fixture run (`basalt-bench ... -t conv --spec 0 --gpu 0,1 --gpu-mode split`) reported 25,042 errors and every
one of them is the same event:

```
========= Trace/breakpoint trap
=========     at void basalt::kernels::<unnamed>::dense_tc_pair_kernel<(bool)1, (bool)1, (bool)0>(...)+0x20
```

One kernel, offset +0x20 (the first instruction): `src/models/qwen4exp/kernels/dense_tc.cu:1026`, the `__trap()`
that stands in for a dense-TC kernel body when `__CUDA_ARCH__ < 900`. A trap surfaces to the host as
`unspecified launch failure` on the next stream query, which is why the message named layer 0 and not this kernel.

**Why it was selected.** `dense_tc_supported()` / `dense_tc_pair_supported()` (`dense_tc.cu:1525,1603`) only ever
tested quant type, width and shared-memory fit. Upstream could get away with that: every card check went through
`cuda_cc_is_ours()`, which was hard-wired to Blackwell. Once the build is for sm_86 that predicate is true on a 3090
too, so the GDN qkv+z pair in `record_gdn.cpp:88,121` took `dense_tc_pair` and trapped. The reference ampere tree
looked fine on this hardware only because it predates the check being loosened - its log is full of
`fallback: dense_tc projection on native_mmvq`.

**Fix.** `dense_tc.cu` now carries `constexpr bool kDenseTcOn = BASALT_CUDA_CC >= 900`; both support predicates answer
no below sm_90 (so `dense_tc_layout` returns `none` and every caller takes its plain-projection fallback), and both
entry points `dense_tc()` / `dense_tc_pair()` refuse with a logged error instead of launching a trap. Verified: the
engine log now prints the same family of warnings as the reference tree,
`verify: warning: fallback: dense_tc projection on native_mmvq (types 1 / 14)` and friends, and decode runs.

**Proof of a sane completion.** `basalt-bench --model Qwen3.8-FN-UD-IQ4_XS.basalt --gpu 0,1 --gpu-mode split
--spec 0 -t conv` completes: `run 1 conv 63.4 tok/s, 1170 tokens`. HTTP with `spec 8`, 262144 ctx, int8 KV:
`/v1/chat/completions` returns ordinary prose and a full `usage` block.

## 9. The next fault: the batched prompt path hangs at layer 0 (open)

Decode works; long prompts do not. A 578-token prompt (`~/prefill_probe.py`) stalls with GPU 0 pinned at 100% and
the server's own stall guard fires:

```
basalt serve: error: no progress for 60 s during a request (reading the prompt (batched):
              layer 0 of the prompt chunk from token 0)
```

- Reproduced at `spec 0` and `spec 8`, same 262144/int8/split config, so it is not the drafter.
- A 38-token prompt prefills fine in the same process (`prompt 38 tokens ... read in 990 ms`), so the short path
  works and the batched chunk path is what wedges.
- The stall report shows the host at layer step 1 and both cards' rings at 0 - nothing on the GPU side rang, while
  the SM is busy, which reads as a spin on a wait no producer will satisfy. Prime suspect is the prompt attention
  chain whose sm_90 asm was guarded earlier (`attn_chain_kernel.cuh`, `attn_chain_bound.cuh`: prefetches made
  no-ops, "barriers report arrived"), i.e. a consumer that is still launched below 9.0 waiting on a producer that
  is not. `gdn_prompt.cu`'s serialised copies (`cp.async.commit_group` + `wait_group 0`) are the second suspect.
  Not diagnosed past that: it needs the same memcheck/racecheck treatment on the prompt chunk, with a hang rather
  than a trap to find.

**No benchmark.** `ab_bench.py` needs a 100k-token prefill, so none was taken on this branch; the baselines
(ampere-3090 535 prefill / 82.8 decode, Strata 1902 / 113.1) still stand. The only measured number from this pass
is decode on the short-prompt path: 63.4 tok/s, `spec 0`, split mode - below the 82.8 of the ampere-3090 tree,
as expected with dense_tc, hc_fused and mid_chain all on unfused fallbacks.

Grade: the decode fault is **measured and fixed** (sanitizer trace, kernel, line, before/after run). The prompt hang
is **measured, not diagnosed**.

## 10. The batched-prompt wedge: a warp barrier inside one thread (fixed, this pass)

The 578-token prompt that pinned GPU 0 at 100% and tripped the stall guard is fixed, and a 100 592-token
prompt now prefills to the end.

**Where it hung.** `basalt-bench -p 578 --gpu 0,1 --gpu-mode split --spec 0` reproduced it every time
(`reading the prompt (batched): layer 0`). Probes around each stage of `prefill/gdn.cpp`
(`Prefill::Run::Chunk::gdn`) settled the bisect in one run:

```
gdn begin / qkv-z proj / a-b proj / gates / gdn_prepare  done (T=87 chunks=6)
(no gdn_chunk line; stall guard fires)
```

So the layer-0 GDN layer was the wedge, and inside it `gdn_prepare_kernel` completed while
`gdn_chunk_kernel` never returned. It is a deadlock, not a slow kernel: the SMs spin at 100% and nothing
the host launches afterwards can run. Short prompts missed it because the engine reads anything up to
about 70 tokens through the batch-window path (`batch windows: 2 rows`) and never enters the prompt
chunk pipeline; the shortest failing prompt is 87 tokens (`-p 64`), and forcing `--prefill 64` (T=64,
4 chunks) still hung, so it was not the stage ring wrapping.

**Root cause, `src/kernels/cuda/gdn_prompt.cu:505-518`.** The sm_86 branch of the mbarrier setup was:

```cpp
if (threadIdx.x == 0) {
    for (int i = 0; i < ST; ++i) { mbar_init(&sm.full[i], 32); mbar_init(&sm.empty[i], NC); }
#if BASALT_CUDA_CC >= 900
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#else
    __syncwarp();          // <-- here
#endif
}
__syncthreads();
```

`__syncwarp()` with its default mask is `__syncwarp(0xffffffff)`: it waits for **all 32 lanes** of the
calling warp. Only lane 0 enters that block, so warp 0 spun there forever and never reached
`__syncthreads()`; the CTA never started, its consumer warps never arrived on `sm.full[]`, and the host
blocked on the stream. `fence.mbarrier_init` is a Hopper instruction, but the sm_86 path needs no fence
at all - the `__syncthreads()` two lines below already orders thread 0's init against every thread's
first mbarrier op (that is the documented Ampere pattern). Fix: drop the `else` branch and say why in
the comment. `gdn_prompt.cu:509-518`.

**Second, conservative guard (`gdn_prompt.cu:320-326`).** `mbar_arrive_cp_async` was rewritten below
sm_90 as `cp.async.commit_group; cp.async.wait_group 0; mbarrier.arrive`, which drains every stage's
copies before the arrival and collapses the four-stage ring to one copy in flight. `cp.async.mbarrier.arrive.noinc`
is sm_80+, and this tree already used it on Ampere. Restored: the async engine performs the arrival when
the thread's prior copies complete, so the ring pipelines again. Measured effect on its own is inside the
prefill numbers below; it never caused the hang (the T=64 run hung with it too).

**What the guards around it got right.** `mbarrier.try_wait` (`gdn_prompt.cu:292`), `mbarrier.try_wait`
in `attn_chain_bound.cuh:16`, `cp.async.bulk`/`cp.async.bulk.prefetch` (`attn_chain_kernel.cuh:95-160`),
the cluster init fence, and `griddepcontrol` are genuinely sm_90. The `attn_chain` prefetch no-ops are
cache hints and harmless, and its "barriers report arrived" is safe only because `mid_chain` is not
launched below 9.0 - the log says so every start (`mid_chain: device not covered (82 SMs, 101376 B optin
smem; need 16, 101376)`). If that ever changes, `bulk_w2s` on sm_86 is a no-op that would hang every
consumer waiting on its transaction bytes.

**Proof.** `basalt-bench -p 578 ... --spec 0`: `run 1 pp578 616 tokens, 93 t/s engine`. ab_bench against
`basalt serve` (127.0.0.1:8090, `basalt-qwen3.8-fn-ud-iq4_xs`, gpu 0,1 **split**, ctx 262144, int8 KV,
spec 0, `--resident-budget-gib 12 --ram-guard-gib 1`):

| label | prompt tokens | prefill tok/s | decode tok/s (stream) | key found | wall |
|---|---|--:|--:|--:|--:|
| mainline-sm86 | 100 592 | **435.2** | **57.3** (57.47) | yes | 311.6 s |
| warmup (2 182 tok) | 2 182 | 78.6 | 4.0 | - | 61.5 s |

`key_found: true` is the proof the whole 100k context was read (the archive key sits at ~60% depth).
The warmup's 4.0 tok/s decode is the first request after load, when the expert tier is still paged in
from the SSD; the engine log shows the prefill climbing 158 -> 435 t/s as the file tier warms.

**Against the baselines** (ampere-3090 535 prefill / 82.8 decode, Strata 1902 / 113.1): this port is
**19% slower on prefill and 31% slower on decode at 100k**. The gap is not the wedge. It is the sm_86
fallbacks still in force - `dense_tc` on `native_mmvq` for every dense projection, `hc_fused` unfused,
`mid_chain` unfused - plus a 12 GiB RAM expert tier on a 48 GiB box, so during the 100k read free RAM fell
to 8.8 GiB and part of the decode streamed from the SSD. Prefill at 262 144 context on this branch also
carries the full 4.2+3.1 GiB elastic KV.

**Still open on sm_86.** `dense_tc` is gated wholesale by `kDenseTcOn` (`dense_tc.cu:1529`), but only its
TMA variants are sm_90; the `dense_tc_block` path uses `cp.async.cg` + `mma.sync.m16n8k32.s8` and would run
on a 3090 inside the 99 KiB smem cap. Splitting that guard (TMA on sm_90, the cp.async block path on
sm_86) is the next decode/prefill win and is not done here. NVFP4/FP8/MXFP8/Q8-TMA products, the QSA v3
prompt attention and the window-gemm products still refuse or fall back, as listed in section 7.
Upstream's stated support boundary is sm_120 on the main card (open issue #1947), so this branch is
deliberately outside it.

Grade: the deadlock is **measured** (probe timeline, `gdn_prompt.cu:505-518`, before/after runs); the fix
is **measured** (578-token prompt completes, 100 592-token prompt prefills with the key recovered); the
benchmark numbers are **measured** on one run with one warmup, split mode, no peer duplication.


## 11. dense_tc block path restored on sm_86 (builds; hardware run blocked this pass)

`sections 8`'s wholesale gate (`kDenseTcOn = BASALT_CUDA_CC >= 900`) was too broad. Only the
TMA / bulk-copy / thread-block-cluster kernels are genuinely sm_90. The block path
(`dense_tc_kernel` -> `dense_tc_block`, `dense_tc.cu:382`) uses `cp.async.cg`
(`dense_tc.cu:405`) and `mma.sync.aligned.m16n8k32.s8` (`dense_tc.cu:69`) - both sm_80 - and
PDL is a no-op below sm_90 (`pdl.hpp:65-77`). Commit `41d67f20e` splits the gate:

- Two gate constants (`dense_tc.cu`, host block): `kDenseTcOn = BASALT_CUDA_CC >= 800` (block
  path) and `kTmaOn = BASALT_CUDA_CC >= 900` (TMA family).
- Device guards `__CUDA_ARCH__ >= 900 -> >= 800` for the mma helpers (:66), `dense_tc_block`
  (:378) and the `dense_tc_kernel` body (:490). The tile / one / pair / wide TMA kernels and
  their `__trap()` stubs stay `>= 900`.
- `layout_of` picks `one` / `tile` only under `kTmaOn`; sm_86 takes `split1` / `split2` (the
  block path). `launch` refuses (log + exit) if the block path's smem exceeds sm_86's 99 KB
  opt-in - measured small here (IQ4_XS split1 ~9.1 KiB, split2 ~16.7 KiB), so it fits.
- `dense_tc_supported` un-gated to `kDenseTcOn`. `dense_tc_pair_supported` / `dense_tc_pair`
  stay `kTmaOn`: the pair kernel is TMA-only, so the GDN qkv+z pair falls back to two single
  `dense_tc` (block) calls on sm_86. The `ncols > kMaxCols` wide int8-row launch is TMA:
  `kTmaOn`; sm_86 tiles columns through the block path instead.

Bit-exactness note: the block path is the same kernel the ampere-3090 tree ran on this card, so
it is expected to match that reference. It is **not** bit-identical to the `native_mmvq`
fallback - `dense_tc.hpp` states the terms are "the native kernels' math with fewer roundings,
not their bits" - so a greedy-identity test against `native_mmvq` is not the right gate; the
right gate is a run against the ampere-3090 output, which was not taken this pass.

`cmake --build build-mainline -j 4` -> `BUILD_EXIT 0`. **No GPU run.** Every attempt to start
`bin\basalt.exe serve` this window failed at `planning weight allocation` with
`gpu-mode split: GPU 0 ... 0.0 GiB free`: two other clones (`basalt-backports-base`,
`basalt-backports`) ran back-to-back `basalt-bench` sweeps (pre_32768, pre_131072 at
`--prefill auto:8192` and `auto:32768`) on both cards for the whole window. The arbiter showed
free at claim time (16:16) but those processes launched at 16:13, 16:20, 16:27, 16:34; none was
mine and none was killed. The dense_tc split is therefore **build-verified, runtime-unverified**.

### The three upstream decode costs, as they stand in this tree

- **#1367 (`--max-running` default).** Already 1: `resolve_batch_slots`
  (`include/basalt/program/flag_rules.hpp:14`) returns 1 for a pooled served start when the flag
  is unset, and `help.cpp:122` prints "default 1". This tree is at upstream 0.7.2's value; nothing
  to change. The bench config pins `max-running: 1` anyway.
- **#777 (`expert_prefetch` / `guess_next` on a <64 MiB L2 card).** No such knob exists for
  qwen4exp. The "guessed experts' prefetch, left out below 64 MiB L2" gate is only in the
  inkling2 backend (`src/models/inkling2/session.cpp:69` `kGuessPrefetchMinL2 = 64 << 20`,
  `:73` the L2 query). qwen4exp has no expert guess-prefetch to toggle, so this cost is not
  present here and not testable.
- **#1587 (`plan_cache_complement` budget churn).** The complement budget and the adaptive
  swaps' free places are sized from one budget in `plan_cache_complement`
  (`src/core/expert_source.cpp`): `spare_bytes` feeds `ram_tier_pack_bytes` at `:694`, the
  lend/pack split at `:675`, and `required_spares` at `:748`. Upstream's one-line fix is at the
  pack-budget call (`:694`): pass `what_fits ? 0 : spare_bytes` so the soft `auto` mode does not
  reserve swap places out of the complement. A forced `--resident-budget-gib` runs `what_fits ==
  false`, so the fix would not change this benchmark's config; and the "if decode jumps when
  adaptive swaps are off" precondition could not be measured (no GPU run). The knobs are
  `--adapt-swaps` (default 96, `options.hpp:129`) and `--adapt-every`; the fix is identified but
  deliberately not applied on an unmeasured hunch.

### Full RAM tier (prepared, not measured)

Total physical RAM on lai is 63.9 GiB. The earlier 57.3 tc/s run used a 12 GiB RAM complement, so
decode streamed part of the stream from the SSD at 100k. A v2 serve config
(`basalt_densetc_262k.json`) raises `resident-budget-gib` to 40 (from 12/16) with ctx 262144, kv
int8, spec 0, gpu 0,1 split, to be confirmed against the startup `RAM floor` / `experts live in`
lines - which the blocked load never reached, so 40 GiB is a target, not a measured floor.

Grade: the gate split is **build-verified** (`BUILD_EXIT 0`) and **runtime-unverified**. The
#1367 / #777 / #1587 findings are **code-verified** (file:line above), not measured. The 100k
prefill/decode numbers from section 10 (435.2 / 57.3) still stand as the branch's measured high
water; nothing in this pass moves them.

## 12. Speculative decoding: 0% acceptance was a NaN draft layer (fixed, measured)

`--spec 8` on this branch reported `acc=0%` and 28.3 decode tok/s against 61.6 at `--spec 0` -
every draft rejected, at ~7 drafts offered and 1 token kept per window. The drafts were not
wrong guesses: they were token id 0, every time, with a reported probability of 1.0.
Greedy output at spec 8 stayed coherent, so the verifier was fine and the drafter alone was
broken.

**Cause.** `hc8_only()` (`src/models/qwen4exp/kernels/hc_fused.cu:1859`) answers true
unconditionally, so the draft layer's hyper-connection matrices are never loaded as bf16
(`src/models/qwen4exp/decode/mtp/load.cpp:49`, the same test sizes the blob at
`decode/mtp/tensors.cpp:53`). The only reader that can use those 8-bit copies is
`hc8_gr_read_multi` (`src/models/qwen4exp/kernels/hc8_gr.cu:317`), whose down read is one
cluster of CTAs through distributed shared memory. The sm_86 port gates it to
`BASALT_CUDA_CC < 90 -> return false`, so every fused hyper-connection read in the drafter
(`fused_gr_read` / `fused_gr_read_multi`, `kernels/fused_gr_body.inc:681,705`) fell through to
the plain bf16 kernels - which then read the int8 copy's address as bf16. Sample values came
back NaN (measured: `sample_[0..7] = nan`), the drafter's head quantizer zeroed them
(`q8_1_finite`), all 40525 draft logits came out exactly 0, greedy argmax picked row 0 and the
verifier rejected it every window.

**Fix** (`hc8_read_supported()`, 13 lines over 4 files): the loader keeps the bf16 matrices
when this build cannot read the 8-bit copies, so the drafter's reads take the plain path that
the main model already uses. Costs 37.5 MiB of VRAM on the draft layer; the main model's
matrices are untouched.

**Measured** (same box, official v2 pack `Qwen3.8-FN-UD-IQ4_XS.basalt`, 262144 ctx, int8 KV,
gpu 0,1 split, 34.5 GiB RAM tier, 100k-token prompt, `ab_bench.py`, 2 runs):

| arm | prefill | decode | acc |
|---|---|---|---|
| spec 8, before | 2597.5 | 28.3 | 0 of 28658 (0%) |
| spec 8, after | 2272.9 | **108.6** | 73.7% (1914/2597), 68.6% (2819/4112) |
| spec 0, before | 2757.9 | 61.6 | - |

Speculative decoding is now 1.76x the spec-0 decode rate instead of a 2.2x loss. Prefill reads
2272.9 against 2757.9: the two spec-0 runs predate the fix, and prefill was not re-run here, so
that 18% is unexamined - it may be the draft layer's own prefill pass, the day's RAM/thermal
state, or noise between loads.

Grade: cause **measured** (NaN sample, zero logits, 0% acceptance reproduced in 4 requests);
fix **measured** at 100k with the acc line above.

## 13. Qwen4-35B-A3B speculative decoding: the drafter from a llama.cpp-style GGUF

Qwen3.8-Flash-Next's drafter reached the pack only from `mtp_fetch.py`'s Flash-Next-schema directory
(`mtp.layers.0.*`, hardcoded H=2560, FF=640, NE=512). Qwen4-35B-A3B ships its MTP layer as llama.cpp
blocks instead: `unsloth/Qwen4-35B-A3B-GGUF`'s `MTP/mtp-...-BF16.gguf` is a 41-block GGUF whose last block
(`blk.40.*`) is the drafter (H=2048, FF=512, 256 experts, split gate/up, and Qwen4's hyper-connections).
The engine's `MtpDrafter` already runs on `ModelGeometry` widths, so the work was all in the converter.

**Converter change** (`tools/convert/model_sections.py`, `convert.py`):

- `Mtp` now reads H, FF and NE from the manifest's own expert shapes (`gate_up_proj [ne, 2*ff, h]`,
  `down_proj [ne, h, ff]`) instead of the module constants. For the Flash-Next manifest the derived values
  equal 2560/640/512, so `mtp/dense` and `mtp/experts` stay byte-identical (the expert-blob formula
  `ne * 3 * (h*ff*18//64)` evaluates to the same 707,788,800 bytes the Qwen3.8 pack holds).
- New `MtpGguf` (through `open_mtp`) reads a llama.cpp-style next-n GGUF. `nextn.eh_proj [2H, H]` is split
  into its two H-wide input halves: `fc_embedding` (the `enorm` side) and `fc_hidden` (the `hnorm` side,
  which the engine applies per hyper-connection stream); `nextn.enorm`/`hnorm` become the two pre-projections'
  norms; the block's `hc_*_down_inject [dim, lr+count]` splits into `input_mix_weight_down` and
  `block_inject`; `nextn.hc_head_*` is the final mixer. The routed experts are separate `ffn_gate_exps`,
  `ffn_up_exps`, `ffn_down_exps` tensors, interleaved to the engine's Q2_0 blob layout. It refuses a GGUF
  whose architecture is not `qwen4exp`, whose widths are zero, or whose tensors do not match the geometry.
- The shipped `data/draft-vocab/qwen4-mtp.txt` (n_vocab=248320, exactly this model's vocabulary) is applied
  automatically for a Qwen4 MTP GGUF, as the checkpoint path already did.

Re-converted `Qwen4-35B-A3B-UD-Q4_K_XL.basalt` with `--mtp-source`/`--force`: 35.455 GiB, block_count still
40, `mtp/dense` 67.7 MiB, `mtp/experts` 226.5 MiB, `mtp/draft_vocab` 424,224 bytes. The drafter loads to
`draft head over 106056 tokens` (40282 base + 65774 added rows).

**Measured** (2x RTX 3090 sm_86, layer split 0-18/19-39, `max-context 262144`, int8 KV, resident experts
24 GiB, `ab_bench.py --target-tokens 100000 --max-tokens 4096 --chars-per-token 3.657`, 1 warmup + 1 run):

| arm | prompt | prefill tok/s | decode tok/s | acc | dl |
|---|---|---|---|---|---|
| spec 0 | 100,593 | 9268 | 98.7 | - | - |
| spec 4 (50-token prompt) | 50 | - | 180.1 | 82% | 3.0 |
| spec 8 | 100,664 | 8551 | **242.6** | 77% | 4.5 |

Consulting `dl` is drafted tokens per verify window. Speculative decoding is 2.46x the spec-0 decode rate at
the same 262144-context config; acceptance (77-82%) is in Qwen3.8's 70-78% band. Prefill reads 8% lower
(8551 vs 9268) - the drafter's prompt pass is not free, and this was one run each, not repeated.

Grades: the pack's `mtp` section and block_count are **measured** (read back with `ModelFile`); acceptance and
decode are **measured** from the serve `s1 done` line and the harness SUMMARY. Prefill's 8% is a single-pair
observation, not a claim.

