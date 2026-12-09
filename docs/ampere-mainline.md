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
