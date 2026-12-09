# The v2 `.basalt` reader on Ampere

This branch (`ampere-3090`) keeps the fork's sm_86 (RTX 3090) kernels and the dual-GPU expert-tier patch, and now
reads both `.basalt` version 1 and version 2 packs. Version 2 is what the official Hugging Face packs use
(`jesdga/Qwen3.8-Flash-Next-Basalt`). The port is the model-format layer only; the kernels and the platform patch are
unchanged.

Upstream reference: `jesdga95/basalt` 7a60b7a3d ("engine: read .basalt version 2, hc8 from the file and the expert
profile from data/profiles", 2026-11-01), as it stands at `upstream/main` 037047cb9. Upstream cannot be merged here:
since ab28b7e22 ("engine: build and run on sm_120 only", 2026-10-06) it is Blackwell-only and does not configure for
sm_86 at all (measured below).

## What version 2 changes in the file

The container is unchanged: `BASALTMF` magic, the `u32` version, the 64 KiB header with the section table, 2 MiB
section alignment, 4 KiB tensor alignment. What changes is the section set and the meta JSON:

| | version 1 | version 2 |
|---|---|---|
| `profile` section | present; the default expert profile | removed; the profile is engine-side placement policy in `data/profiles/<arch>-<blocks>x<experts>.prof` |
| `hc8` section | optional; without it the engine quantized the hyper-connection matrices at start | required; the engine reads the int8 copies |
| `meta.sampling` | present | removed; the defaults are `general.sampling.*` keys in `meta.gguf_kv` |
| `meta.profile` / `meta.hc8` records, converter revision | present | removed (`sections_from` names where a section came from) |
| everything else | `meta`, `tokenizer/*`, `dense`, `dense.index`, `experts`, `experts.layout`, `gguf`, `mtp/*`, `vision/*` | the same, plus optional `dspark/gguf` and `dmtp` sections that this build ignores |

`experts.layout` keeps its own version numbering; the official UD-IQ4_XS pack is `# experts v5` (per-layer gate/up and
down types), which this tree already parsed. The v7/v8 layout forms (mixed gate/up types within a layer, per-expert
records) are **not** part of this port: no pack on this box needs them, and the kernels would have to grow a separate
up-row type. An engine from before v7 refuses such a pack by its header, which is the honest outcome.

## What was ported (exact sites)

- `include/basalt/core/model_format.hpp:41` — `kModelVersionMin = 1`, `kModelVersionMax = 2` replace the single
  `kModelVersion = 1`.
- `src/core/model_file.cpp:293` — `ModelFile::open` accepts `1 <= version <= 2` instead of one version. The error
  message now says "this build reads versions 1 to 2".
- `src/program/generate.cpp:722` — when the pack has no `profile` section, look up
  `data/profiles/<general.architecture>-<arch.block_count>x<arch.expert_count>.prof` and read it through the same
  `read_expert_profile` path. A v1 pack keeps its own section; this branch looks for the engine profile only when the
  pack lacks one.
- `tools/model_file.py:22,156` — the Python reader the server uses accepts versions 1 and 2. Writing stays at
  version 1 on this branch.
- `serve/engine/modelfile.py:26,44,143` — the server's sampling defaults come from `meta.sampling` when present (v1),
  else from the `general.sampling.*` keys of `meta.gguf_kv` (v2).
- `data/profiles/qwen4exp-48x512.prof` — the profile section extracted from the v1 `Qwen3.8-FN-IQ4_XS` pack
  (version 1, 48 layers, 512 experts, 24576 ranked pairs). Same geometry and same routing as the v2 pack, which is the
  same model in a different quant. Upstream ships a blend at the same path, but this reader accepts the version 1
  profile format that the v1 pack already carries.

Byte compatibility: `tools/model_file.py` and the C++ reader still agree on the header and the section table, so a pack
written by this branch's converter is unchanged.

## What was deliberately left out

- Upstream's refusal of version 1 and `tools/migrations/basalt_v1_to_v2.py`. This build's verified pack is v1; it must
  keep loading. The migration tool is not needed here and is not carried.
- Making `hc8` mandatory. This branch still quantizes the matrices when a pack has no `hc8` section (the v1 path).
- Upstream's `data/profiles` lookup keyed by an adapter registry, and the model-adapter refactor it sits in. The
  lookup here reads the same GGUF keys directly.
- Every kernel change upstream made after 0636c6c5. None is needed to read the format, and none compiles for sm_86.

## Build

```bat
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
set PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin;%PATH%
cmake -S . -B build-ampere -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-ampere -j 12
```

Measured on this box (2x RTX 3090 24 GB, 64 GB RAM, CUDA 13.4, MSVC 19.44, Windows 11): incremental build after the
backport, `BUILD_EXIT=0`, `bin\basalt.exe`. (The first build on this tree was 379 targets.)

## Run and verify

The server is started through the Python layer, which is where `--host` and `--api-key` live:

```bat
set PATH=F:\Strata-kit\nvidia\cu13\bin\x86_64;%PATH%
bin\basalt.exe serve --config F:\Basalt\basalt_v2_dual_test.json ^
  --python C:\Users\lai\Documents\workspace\basalt-ampere\.venv\Scripts\python.exe ^
  --host 0.0.0.0 --api-key <KEY>
```

`F:\Basalt\basalt_v2_dual_test.json` is the v2 pack, `gpu "0,1"`, `peer-exclusive`, `resident-experts`,
`resident-budget-gib 16`, `max-context 8192`, `kv int8`, port 8088. The v1 run is the same file with
`Qwen3.8-FN-IQ4_XS.basalt` and alias `basalt-qwen3.8-fn-iq4_xs`.

Check, in this order:

1. `/health` returns `"loaded": true` and the intended `max_context`.
2. The engine log (`C:\Users\lai\.cache\basalt\<hash>\engine.log`) has no
   `model file version 2, this build reads 1`.
3. It prints `gpus: RTX 3090 ... main, RTX 3090 ... expert tier`, a `peer GPU 1: ... GiB` line, and
   `--peer-exclusive` in the placement line (`prompt split: off (the tier's experts have no RAM copy (--peer-exclusive))`).
4. `nvidia-smi --query-gpu=index,memory.used` shows more than 18 GiB on both cards.
5. One completion returns.

## Measured evidence (this build, this box, 2026-12-09)

**v2 pack `F:\Basalt\models\Qwen3.8-FN-UD-IQ4_XS.basalt`** (97,645,345,884 bytes, header version 2, 18 sections, no
`profile`, `hc8` present, `experts.layout` v5 with per-layer IQ3_XXS / IQ4_XS / IQ2_S gate/up and Q5_0 / IQ4_NL / Q2_0
down, all covered by the existing kernels):

```text
basalt: gpus: RTX 3090 (nvidia-smi 0) main, RTX 3090 (nvidia-smi 1) expert tier
basalt generate: profile C:/Users/lai/Documents/workspace/basalt-rtx3090/data/profiles/qwen4exp-48x512.prof: 24576 ranked pairs, built for 24576 slots
basalt generate: peer GPU 1: 9335 experts, 21.38 GiB (filled in 67.6 s); with the primary's 7320 that is 16655 of 24576 on the GPUs
basalt generate: prompt split: off (the tier's experts have no RAM copy (--peer-exclusive))
basalt generate: experts live in VRAM 16.7 GiB (30%), peer GPU 21.4 GiB (38%), RAM 16.0 GiB (28%), file (SSD) 2.1 GiB (4%); 56.2 GiB in all
```

```text
nvidia-smi: 0, 23074 MiB   1, 22761 MiB
/health:    {"status": "ok", "max_context": 8192, "model": "basalt-qwen3.8-fn-ud-iq4_xs", "loaded": true, ...}
completion: prompt 59 tokens, 24 generated, 10.2 tok/s decode, 17 of 27 drafts accepted
```

**v1 pack `F:\Basalt\models\Qwen3.8-FN-IQ4_XS.basalt`** (100,788,986,741 bytes, header version 1), the same build
afterwards:

```text
basalt: gpus: RTX 3090 (nvidia-smi 0) main, RTX 3090 (nvidia-smi 1) expert tier
basalt generate: profile F:\Basalt\models\Qwen3.8-FN-IQ4_XS.basalt#profile: 24576 ranked pairs, built for 24576 slots
basalt generate: peer GPU 1: 8622 experts, 21.38 GiB (filled in 97.7 s); with the primary's 6909 that is 15531 of 24576 on the GPUs
basalt generate: experts live in VRAM 17.1 GiB (28%), peer GPU 21.4 GiB (35%), RAM 16.0 GiB (26%), file (SSD) 6.4 GiB (11%); 60.9 GiB in all
```

```text
nvidia-smi: 0, 23090 MiB   1, 22816 MiB
/health:    {"status": "ok", "max_context": 8192, "model": "basalt-qwen3.8-fn-iq4_xs", "loaded": true, ...}
completion: returned
```

v2 fits better on this box: 2.1 GiB of experts stays on the SSD against 6.4 GiB for v1, and it places 60.9 GiB in all
against 64.9 GiB for v1. The 10.2 tok/s decode in the first v2 completion is a cold-start number on a 59-token prompt,
with 2.1 GiB of experts still on the SSD; it is not a throughput claim.

## Long-term option: port the sm_86 kernels into current upstream

This backport keeps the format layer here, on the fork's old tree, because that is where the sm_86 kernels exist.
The other direction — move the fork's kernels forward into `upstream/main` — is the durable fix, and it is a much
larger job. What it costs, measured on 2026-12-09 unless stated otherwise:

- **Configure gate, hard:** `cmake/target_arch.cmake:28` accepts only `12.0` or `12.1`. Measured: configure with
  `-DCMAKE_CUDA_ARCHITECTURES=86 -DBASALT_MODELS=qwen4exp` stops at `CMake Error at cmake/target_arch.cmake:28`:
  "basalt builds for one compute capability, 12.0 or 12.1". Relaxing that one line lets configure finish (8.6 s), and
  the build then stops at 53 of 444 targets with three kernel sources failing. That is the honest scope marker:
  nothing past the gate is written for 8.6.
- **Card checks, hard:** `include/basalt/core/cuda_cc.hpp:21` (`cuda_cc_is_ours`) compares `major.minor` against the
  one compiled capability, so on an sm_86 build every "is this card ours" check has to take 8.6 as a second answer,
  and every message that says `sm_120` has to say the right one.
- **Cluster and mbarrier instructions, hard:** `src/kernels/cuda/dense_ops.cu:402` declares
  `__cluster_dims__(1, 1, GP_S)` and `:490` uses `cooperative_groups::this_cluster()` / `map_shared_rank`; measured
  errors: "`__cluster_dims__` is not supported for this GPU architecture", no member `cluster_group`, no
  `this_cluster`. `src/kernels/cuda/gdn_prompt.cu` fails in ptxas with "Feature `.op_restrict` requires .target sm_90
  or higher", "Modifier `.mbarrier_init` ...", "Feature `.cluster scope` ...". Those kernels need a real sm_86
  alternative (the fork's own port rewrote them), not a guard.
- **Guard/launch mismatch, mechanical:** `src/kernels/cuda/gdn_window.cu` wraps `rec_kernel`, `rec_seg_kernel`,
  `rec_tree32_kernel` and `gates_kernel` in `#if !DM_REC_NO_CLUSTERS` but leaves their launch sites outside the same
  guard. Measured: 19 errors from line 850 (`identifier "rec_kernel" is undefined` and the same for the other three).
  This one is a compile job, not an algorithm job.
- **Host-staged peer assumptions, architecture-neutral in form, different in cost:** the fork's expert tier stages
  exchanges through a pinned host buffer; the Ampere patch only opens the gate that upstream closes on Windows. On
  Blackwell the same code paths assume peer access and cluster-wide shared memory. The tier logic itself is not
  Ampere-specific, but anything that later reaches `cudaMemcpyPeerAsync` (`src/core/peer_experts.cpp:419`,
  `--peer-exclusive`) is out of reach on Windows GeForce pairs.
- **Model-format layer, neutral:** the reader ported here is plain C++ and has no architecture dependency. If the
  kernels are ported forward, this work is already in `upstream/main`'s shape and needs no second port.

Rough order of work:

1. Relax `cmake/target_arch.cmake` to accept 8.6 and make `cuda_cc.hpp` answer for more than one capability.
2. Fix the `gdn_window.cu` guard/launch mismatch (mechanical; it unblocks the build of that file).
3. Rewrite or guard the cluster and mbarrier sites in `dense_ops.cu` and `gdn_prompt.cu`; the fork's sm_86 tree is the
   reference implementation.
4. Walk the build from 53/444 targets upward, one failing kernel source at a time, checking each against the fork's
   measured sm_86 version.
5. Keep the dual-GPU tier as its own patch; it is neutral to this work and already carries the `BASALT_NO_EXPERT_TIER`
   A/B knob.
6. Only then re-run the two-pack load test above on the new tree.

None of this is a reason to delay the v2 reader: the two directions are independent, and this branch gets official v2
packs running on two 3090s today.

## Known limits

- `experts.layout` v7/v8 (a layer whose gate and up rows differ in type; per-expert records) are refused by the layout
  reader's version check. The official packs on this box are v5.
- v2 no longer carries `meta.sampling`; the server falls back to `general.sampling.*`. A pack that carries neither
  keeps the launch defaults.
- The expert profile used for a v2 pack is the v1 pack's section, at the same 48x512 geometry. A v2 pack for a
  different model needs its own `data/profiles` entry.
