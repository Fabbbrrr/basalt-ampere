# ampere-mainline: the sm_86 port onto current upstream

Work log for the branch `ampere-mainline` of Fabbbrrr/basalt-ampere, based on jesdga95/basalt `main`
(`037047cb9`, the v2-era tree that is Blackwell-only: `cmake/target_arch.cmake` accepts 12.0/12.1 and
`include/basalt/core/cuda_cc.hpp` builds every card check around one capability).

Target: build and run on 2x RTX 3090 (sm_86) on lai, keeping the Blackwell path untouched.

Every figure here is measured on lai: CUDA 13.4.59, MSVC 19.44, Ninja, `-DCMAKE_CUDA_ARCHITECTURES=86
-DBASALT_MODELS=qwen4exp -DCMAKE_BUILD_TYPE=Release`, `-j 4` (a GPU benchmark owns the CPU while this is
written). Nothing in this log is a run on a GPU - see "Not attempted".

## 1. The architecture gate (fixed)

- `cmake/target_arch.cmake:27` accepted only `120|121`; now `86|120|121`.
- `BASALT_CUDA_ARCH_A` (`cmake/target_arch.cmake:33`) is the architecture-**specific** target (`120a-real`)
  used by the FP4 / block-scaled mma kernels (`CMakeLists.txt:965,2594,2617,2636,...`,
  `src/models/qwen4exp/qwen4exp.cmake:69,74`). Ampere has no `a` variant, so for 86 it is set to plain
  `86`. Those targets are still expected to fail - they use instructions sm_86 does not have - and are a
  blocker listed below.
- `include/basalt/core/cuda_cc.hpp:21` (`cuda_cc_is_ours`) already compares against `kCudaCC`, which is
  `BASALT_CUDA_CC` from the build. The other card checks all route through it
  (`src/core/device.cu:277`, `src/program/gpu_select.cpp:177-185`,
  `src/models/qwen4exp/load/qfn_run.cpp:180`, `src/models/qwen4exp/kernels/hc_fused.cu:1681`), so nothing
  else spells "12.0" and sm_86 is accepted once the build is for 86. Only the comments needed updating.

Measured: `cmake` configure succeeds and reports `basalt: x86-64, AVX2 / AVX-512 CPU kernels; CUDA arch 86`,
`basalt: models qwen4exp`; the build then starts.

## 2. First real build: 444 targets, stops after 52

`cmake --build build-mainline -j 4` ended `BUILD_EXIT 1` with three failed CUDA objects out of 444 targets.
The errors, verbatim in kind:

- `dense_ops.cu(402)`: `__cluster_dims__ is not supported for this GPU architecture`;
  `dense_ops.cu(490)`: `namespace "cooperative_groups" has no member "cluster_group"` / `"this_cluster"`.
- `gdn_window.cu`: 19 host-side errors - `identifier "rec_kernel" is undefined` (850), `rec_seg_kernel`
  (852), `rec_tree32_kernel` (867,870), `gates_kernel` (899-901), `seg_conv_kernel` /
  `rec_split_seg_kernel` (920-923). Cause: `gdn_window.cu:201` guarded the *device* pass with
  `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900`, which the host pass does not see the same way, and
  the guard also wrapped three plain-block kernels (`seg_conv_kernel`, `rec_split_seg_kernel`,
  `gates_kernel`) that have nothing to do with clusters.
- `gdn_prompt.cu` (ptxas): `Feature '.op_restrict' requires .target sm_90 or higher`,
  `Modifier '.mbarrier_init'`, `Feature '.cluster scope'`, `Feature 'mbarrier.try_wait.parity'` - the
  chunk pipeline (`gdn_chunk_kernel`, `gdn_prompt.cu:473`) is an sm_90 pipeline.

## 3. What "Ampere fallback" means per blocker

- **dense_ops gdn_gating_proj** (`dense_ops.cu:398-507`): the Blackwell kernel splits K over a cluster of
  8 blocks (GP_S = 8) and sums the partials through distributed shared memory. On sm_86 `GP_S = 1` and one
  block runs the whole K; its own partial sums are the complete dot product, so the `cluster.sync()` /
  `map_shared_rank` part is dropped. **Numerics differ**: the Blackwell path adds eight partial sums in
  rank order, the Ampere path accumulates the whole K serially in one accumulator. Both are FP32, both
  deterministic; they are not bit-identical.
- **gdn_window** (`gdn_window.cu`): the cluster kernels (`rec_kernel`, `rec_tree32_kernel`,
  `rec_seg_kernel`) are compiled out below sm_90 and `dec_gdn_rec` calls `dec_gdn_rec_split` instead, which
  `include/basalt/kernels/gdn_window.hpp` documents as "the same bits as dec_gdn_rec". `dec_gdn_rec_seg`
  (the one-launch segmented window) has no gates buffer of its own, so its sm_86 form refuses loudly instead
  of inventing gates: callers must use `dec_gdn_gates` + `dec_gdn_rec_seg_split`. **Remaining blocker**:
  find or make the call chain that uses `dec_gdn_rec_seg` (verify path,
  `src/models/qwen4exp/decode/verify/record_gdn.cpp:93`) go through the split form.
- **gdn_prompt**: not attempted yet. The sm_90 pipeline (mbarrier ring + cp.async bulk) has to be replaced
  by the older tree's equivalent kernel (`git show 0636c6c5:src/kernels/...`) or by a plain-block version.
  This is the largest remaining item.
- **FP4 / block-scaled targets** (`BASALT_CUDA_ARCH_A`): sm_86 has no FP4 tensor core mma. These targets
  must be excluded from the sm_86 build and the model must take a non-FP4 prefill path. Not attempted.

## Not attempted

- No GPU run, no model load, no serve: a benchmark owned both cards for the duration of this session.
- No attempt to make sm_86 bit-identical to Blackwell anywhere it cannot be; where the fallback changes
  numerics it is written above.
- Never pushed to jesdga95/basalt; `ampere-3090` untouched.
