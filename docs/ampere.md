# Ampere setup

This branch is the Ampere fork rebuilt on the latest upstream tree. Its base is `upstream/main` at
the time of the branch, so it carries the current model-file reader (version 2), the current CLI, and the current
Blackwell kernels. What it does not carry yet is the fork's sm_86 kernel port.

**State of this branch, plainly:**

- The build gate accepts 8.6 (`cmake/target_arch.cmake:28`). Everything else in the tree is upstream's, written for
  compute capability 12.0/12.1.
- Configuring with `-DCMAKE_CUDA_ARCHITECTURES=86` gets past the gate; the kernel sources then fail to compile, because
  they use Blackwell instructions that have no sm_86 form. The measured failure is in
  [what builds today](#what-builds-today).
- The dual-GPU expert-tier behaviour the fork was made for is carried here as `platform::gpu_expert_tier()`, and it is a
  no-op on this base: upstream removed the gate the patch used to open (see
  [dual-GPU expert tier](#dual-gpu-expert-tier-on-ampere)).
- For a branch that builds and runs on two RTX 3090s today, use `ampere-3090` in the same fork. It is the fork's own
  tree (its last upstream merge predates upstream's Blackwell-only change) with the same patch and the same
  documentation, measured on this box.

The rest of this page is the fork's own Ampere material: quant choices, Windows build, validation, and the measured
A/Bs. The numbers in it were taken on the fork's tree, not on this branch, and say so where they appear.

## What builds today

```bat
call vcvars64.bat
cmake -S . -B build-ampere -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DBASALT_MODELS=qwen4exp
cmake --build build-ampere -j 12
```

`-DBASALT_MODELS` is required upstream; `qwen4exp` is the Qwen3.8-Flash-Next architecture. The configure step passes with
8.6 (`-- basalt: CUDA arch 86`), so this branch's gate is what it says it is.

The build stops at 58 of 444 targets. Three kernel sources fail, 22 error lines:

- `src/kernels/cuda/dense_ops.cu:402`: `error: __cluster_dims__ is not supported for this GPU architecture`.
- `src/kernels/cuda/dense_ops.cu:490`: `cooperative_groups` has no `cluster_group` and no `this_cluster`.
- `src/kernels/cuda/gdn_window.cu`: 19 errors from line 850 (`rec_kernel`, `rec_seg_kernel`, `rec_tree32_kernel`,
  `gates_kernel` are undefined): the kernels are inside a Blackwell-only guard, the launch sites are not.

Ninja stops at the first failing batch, so 58 is where it stopped and three is a floor on the number of sources that
would need the port, not a total. The fork's own port touched 39 files and 627 lines; the tree has moved thousands of
commits since then.

No 12.0 build of this branch was run for this page, so its Blackwell path is untested here; the branch exists as the current tree plus the fork's material, not as a verified Blackwell build.

The two host files this branch's patch touches compile clean: `cl /Zs` on `src/platform/system.cpp` and
`src/program/cli/gpu.cpp` both exit 0 against this build tree, so the branch's own code is not what stops the build.

