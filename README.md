<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-lockup-dark.png"><img src="assets/basalt-lockup-light.png" alt="Basalt" width="480"></picture></p>

> ### This is the `basalt-ampere` fork: Basalt on Ampere (RTX 3090, sm_86)
>
> Upstream Basalt requires a **Blackwell** main card (sm_120) and stopped building for older cards on
> 2026-10-06 (`ab28b7e22`). Its documented position is that a non-Blackwell card may only act as a peer
> expert tier (`-DPEER_AMPERE=ON`, PR 442) or a vision sidecar (PR 399). The open question *"can a 3090 be
> the main card?"* is upstream issue #1947, unanswered.
>
> **This fork answers it with working code.** It takes current upstream, restores an sm_86 build, and runs
> the whole engine on two RTX 3090s: main card, expert tier, drafter, 262144 context, OpenAI/Anthropic API
> and the web UI. Every number below was measured on the hardware the fork targets, not projected.
>
> **Hardware tested:** 2x RTX 3090 24 GB (GA102, sm_86, 6 MiB L2), 64 GB system RAM, Windows 11 x64,
> CUDA 13.4, MSVC 19.44, CMake + Ninja, F: NVMe. Note the cards run at **PCIe Gen4 x4** on this box: that
> costs load time and RAM-tier streaming (~6.5 GB/s measured) but not decode, where traffic stays near
> 35 MB/s and `pcie=0.0%` of experts cross the bus.
>
> #### Measured, 262144 context, ~100k-token prompt, `ab_bench.py`
>
> | model / pack | spec | prefill tok/s | decode tok/s | notes |
> |---|---|---|---|---|
> | Strata 0.1.56, Qwen3.8 orca IQ4_XS | 4 | 1902 | 113.1 | the engine this fork replaces, for reference |
> | **Qwen3.8-Flash-Next UD-IQ4_XS** | 0 | 2758 | 61.6 | |
> | **Qwen3.8-Flash-Next UD-IQ4_XS** | 8 | 2269 | **125.9** | draft acceptance 70-78% |
> | **Qwen4-35B-A3B UD-Q4_K_XL** | 0 | 9180 | 98.4 | 41.2 GiB placed, KV 3.6 + 2.4 GiB |
> | **Qwen4-35B-A3B UD-Q4_K_XL** | 8 | 8598 | **157.8 - 242.6** | acceptance-dependent: 62% gave 157.8, 77% gave 242.6 |
>
> All runs recalled the buried `ARCHIVE-KEY`, so the numbers are not from truncated prompts.
>
> #### What this fork changes, and why
>
> 1. **The build accepts sm_86** (`cmake/target_arch.cmake`), and the card checks are capability-based
>    instead of sm_120-only.
> 2. **The sm_90 asm family is gated, not deleted.** TMA/`cp.async.bulk`, thread-block clusters,
>    `griddepcontrol` and FP8 block-scaled MMA stay behind `>= 900`; everything Ampere *does* have
>    (`cp.async`, `mma.sync`, dp4a, cuBLAS int8) is used. Where a Blackwell kernel has a usable Ampere
>    form, the port compiles it: `dense_ops` runs a no-cluster `GP_S = 1` path, `gdn_prompt` keeps its
>    `cp.async` pipeline, `i8_gemm` uses dp4a or cuBLAS `COMPUTE_32I`.
> 3. **`dense_tc` is split, not disabled.** Only the TMA variants are sm_90; the `cp.async.cg` +
>    `mma.sync.m16n8k32.s8` block path (`dense_tc.cu:378`) now builds and runs on a 3090. Before this,
>    the support predicate ignored the architecture and a `__trap()` stub was selected: it reported as
>    `verify batch: layer 0 never rang (unspecified launch failure)`.
> 4. **Two real bugs fixed, both found by measurement:**
>    - the GDN prompt-chunk deadlock: `__syncwarp()` was called inside `if (threadIdx.x == 0)`, so warp 0
>      never reached the `__syncthreads()` and the CTA never started (`gdn_prompt.cu:505-518`). It pinned
>      a card at 100% and the stall guard fired on any prompt over ~70 tokens.
>    - the drafter NaN: `hc8_only()` returned true unconditionally (`hc_fused.cu:1859`) while the only
>      reader of the 8-bit hyper-connection copies is a cluster kernel this port refuses. Every draft
>      logit was zero, so speculative decoding accepted 0% and cost 2.2x on decode.
> 5. **The v2 model file is readable.** Upstream moved the container to version 2; the fork backports the
>    v2 reader (and the profile fallback a v2 pack needs) so the official packs load.
> 6. **Qwen4's drafter works.** `Mtp` derives its widths from the manifest instead of hardcoding
>    Qwen3.8's 2560/640/512, and `MtpGguf` ingests llama.cpp-style next-n GGUFs (split `eh_proj`, split
>    `hc_*`, interleaved gate/up experts into the engine's Q2_0 blob layout).
>
> #### What is not done, and what is left out
>
> - **No NVFP4, FP8, MXFP8 or Q8-TMA path.** Ampere has no block-scaled FP8 tensor core and no TMA. Those
>   kernels refuse loudly rather than emulate, so the official NVFP4/MXFP8 packs cannot run here.
> - **No QSA v3 prompt attention, no window-gemm products, no cluster MoE.** They fall back to the older
>   kernels; that is where some of the prefill gap comes from.
> - **`mid_chain` is unfused on this port** (`device not covered (82 SMs ...)`), which is also why the
>   verify-window correctness fix cannot close its bug here: `--spec 7/8` still differs from `--spec 2-6`
>   in greedy output on this branch. That is a known, open defect.
> - **Qwen4 spills 7.7 GiB of experts to RAM** at 262144 context (cuda0 9.9 / cuda1 12.9 / ram 7.7). The
>   cards finish at 19.0 / 22.4 GB, so this is a tuning target, not a wall.
> - **Speculation costs ~6-8% prefill** because the drafter runs its own prompt pass.
> - **No quality gate has been run yet.** Greedy identity against llama.cpp on the same GGUF, and a
>   perplexity/KLD comparison, are designed (`tools/greedy_identity.py`, `tools/ppl_gate.py`) but not
>   executed. Treat output quality as unverified until they are.
> - **Context beyond 262144 is untested** on Qwen4, though it advertises 1,048,576 and its KV cost is
>   cheap (only 10 of 40 layers carry full attention).
> - **Not upstreamed.** This fork is outside upstream's supported boundary on purpose. Nothing here is
>   sent to `jesdga95/basalt`.
>
> #### Branches
>
> | branch | what it is |
> |---|---|
> | `ampere-mainline` | **current upstream + the sm_86 port. This is the one to use.** |
> | `ampere-3090` | the older tree (2026-10-30) + the dual-GPU expert-tier patch + the v2 reader. Slower prefill (535 vs 2269), kept for reference and as a fallback. |
> | `ampere-backports` | two upstream fixes ported onto the old tree (q6k head rescore, mid-chain windows). Note that the mid-chain fix cannot take effect on Ampere. |
>
> Details, per-change measurements and the failure log: [`docs/ampere-mainline.md`](docs/ampere-mainline.md).
> The benchmark table and method: [`docs/ampere-results.md`](docs/ampere-results.md).
>
> #### Build (Windows x64, sm_86)
>
> ```bat
> call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
> set PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin;%PATH%
> cmake -S . -B build-ampere -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
> cmake --build build-ampere -j 12
> bin\basalt.exe serve --config <your-v2-config.json>
> ```
>
> On this box `cmake` lives in a venv (`F:\Strata-kit\.venv\Scripts`), and the serve layer needs a Python
> with `regex` installed ahead of the system one. Both are environment facts, not repo requirements.

---

Basalt is a local inference engine for large language models: **Qwen3.8-Flash-Next**, **DeepSeek-V4.1-Flash**, **Qwen3.8-27B**, **Qwen4-35B-A3B**, **Qwen3.6-35B-A3B**, **Hy4-flash**, **Inkling 2 Mini**, **ERNIE-5.5-Flash**, **Gemma 4** and **GLM-5.3-Flash**. It runs
on an NVIDIA Blackwell GPU (sm_120) on Linux and Windows x64, and on the integrated Blackwell of the DGX Spark and the RTX Spark
(Arm64, sm_121), with what does not fit in VRAM
(the experts of a mixture-of-experts model) in system RAM, and optionally on more GPUs. The server speaks the OpenAI and Anthropic APIs. Website: [basalt.jgulfo.com](https://basalt.jgulfo.com).

<p align="center"><img src="docs/img/frontend.gif" alt="The Basalt web UI while a reply streams" width="720"></p>

**Help wanted:** spare Blackwell compute for testing? See [Contributing](CONTRIBUTING.md#other-ways-to-help).

Questions, help or just hanging out: join the [Discord](https://discord.gg/HMakYWw9G6).

<p align="center">
  <a href="https://github.com/sponsors/jesdga95"><img src="assets/donate/github.svg" height="44" alt="Sponsor on GitHub"></a>
  <a href="https://ko-fi.com/jesdga"><img src="assets/donate/kofi.svg" height="44" alt="Support on Ko-fi"></a>
  <a href="https://paypal.me/jesdga"><img src="assets/donate/paypal.svg" height="44" alt="Donate on PayPal"></a>
</p>

## Requirements

- Linux x86-64 with AVX2, or Windows 10 1903+ x64, with an NVIDIA Blackwell GPU (compute capability 12.0) ([platforms](docs/platforms.md)).
- Or a DGX Spark or another GB10 machine: Linux Arm64 with its integrated Blackwell GPU (12.1) ([Arm64](docs/arm64.md)).
- Or an RTX Spark laptop: Windows on Arm with the N1X's integrated Blackwell GPU (12.1) and CUDA 13.4+ ([Arm64](docs/arm64.md#windows-on-arm)).
- CUDA 13.
- CMake 3.24+ and Ninja, GCC 13+ (Linux), Python 3.12+, and enough system RAM for the experts that do not fit in VRAM.
- The prebuilt Linux archives need glibc 2.38 and a libstdc++ with `GLIBCXX_3.4.32` (GCC 13's), so they do not run on Ubuntu 22.04 (glibc 2.35). Build from source or use the container image there ([platforms](docs/platforms.md#release-archives)).

## Quick start

Prebuilt Linux and Windows archives for x64 and Arm64 are attached to each
[release](https://github.com/jesdga95/basalt/releases) ([what they need](docs/platforms.md#release-archives)); otherwise build from source:

```sh
git clone https://github.com/jesdga95/basalt && cd basalt
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=all
cmake --build build                     # bin/basalt, bin/basalt-bench, bin/basalt-probe, bin/basalt-vision
                                        # Windows: from an x64 VS 2022 prompt, an Arm64 machine from an Arm64 one
                                        # ([platforms](docs/platforms.md#building-on-windows))
                                        # Ninja runs one compile a CPU thread; another generator: [building](docs/building.md#the-generator)
                                        # -DBASALT_MODELS is required: all, or the ids of the models you want, such as -DBASALT_MODELS=qwen4exp ([building](docs/building.md#building-only-some-models))
pip install -r requirements.txt
hf download jesdga/Qwen3.8-Flash-Next-Basalt Qwen3.8-FN-NVFP4-DQ6_K.basalt --local-dir models
```

Put the settings in `basalt_config.json`:

```json
{
  "version": 2,
  "models": [{ "model": "models/Qwen3.8-FN-NVFP4-DQ6_K.basalt", "gpu": "0,1", "gpu-mode": "peer", "kv": "int8" }],
  "engine": { "resident-experts": true },
  "server": { "port": 8080 }
}
```

```sh
bin/basalt serve --config basalt_config.json
```

The server listens on 127.0.0.1. Every setting: [configuration](docs/configuration/index.md). More examples:
[example configurations](docs/configuration/examples.md).

## Models

| Model | Context | Drafter | Images | Pack | Precision |
|---|---|---|---|---|---|
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K, longer with YaRN | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | [precision](docs/precision/qwen38-flash-next.md) |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) ([STQ](docs/models/deepseek41.md#community-stq-packs)) | [precision](docs/precision/deepseek41.md) |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) | [precision](docs/precision/qwen38-27b.md) |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | DFlash 2, MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) | [precision](docs/precision/qwen4-35b-a3b.md) |
| [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md) | 262K | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) | [precision](docs/precision/qwen36-35b-a3b.md) |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | DFly2 | yes | [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) ([hybrids](docs/models/hy4-flash.md#community-hybrid-packs)) | [precision](docs/precision/hy4-flash.md) |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) | [precision](docs/precision/inkling2.md) |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | DSpark | no | [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) | [precision](docs/precision/ernie55.md) |
| [Gemma 4](docs/models/gemma4.md) | 262K | assistant drafter | 26B A4B and 31B | [Hugging Face](https://huggingface.co/jesdga/Gemma-4-Basalt) | [precision](docs/precision/gemma4.md) |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | the pack's own | next-n, off by default | no | [convert from Unsloth's GGUFs](docs/models/glm-5-3-flash.md#pack) | [precision](docs/models/glm-5-3-flash.md#against-the-bf16-reference) |

Every model reads documents (PDF, text), and its drafter is on by default unless the table says otherwise.

STQ-Trellis (`v8`) packs use mixed-bitrate per-expert trellis quantization (1.50 to 4.00 bpw) for smaller RAM footprints and lower KLD at matched size; currently supported for DeepSeek-V4.1-Flash (single GPU and two-GPU `--gpu-mode split`), with `--gpu-mode peer` and further models to follow.

All models compared, with each one's context limit, flags and cards: [models](docs/models/index.md).

## Video

Qwen4-35B-A3B, Qwen3.8-Flash-Next and Qwen3.8-27B read video; DeepSeek, Hy4-flash, Inkling 2 Mini, ERNIE-5.5-Flash, Gemma 4 and GLM-5.3-Flash do not. A video is named like an image in a chat message, and needs
`--vision` and FFmpeg on the machine. Flash-Next decodes frames on the GPU with NVDEC; the 27B decodes them on the CPU.
How a request names a video, and the limits: [video](docs/running.md#video).

## Documentation

- **Ampere (sm_86) known issues:** [known issues](docs/known-issues.md) - read this first on an RTX 3090. The verify window faults with int8 KV at depth; `kv: q4_0` works, and 1M context is not reachable yet.

- **Run:** [running](docs/running.md), [configuration](docs/configuration/index.md), [models and the router](docs/configuration/models.md),
  [sampling](docs/configuration/sampling.md), [image sources](docs/configuration/image-sources.md),
  [documents](docs/configuration/documents.md),
  [diagnostics](docs/configuration/diagnostics.md), [basalt-probe](docs/probe.md), [platforms](docs/platforms.md).
- **Models:** [models](docs/models/index.md), [Flash-Next](docs/models/qwen38-flash-next.md), [DeepSeek](docs/models/deepseek41.md),
  [Qwen3.8-27B](docs/models/qwen38-27b.md), [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md), [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md), [Hy4-flash](docs/models/hy4-flash.md), [Inkling 2 Mini](docs/models/inkling2.md),
  [ERNIE-5.5-Flash](docs/models/ernie55.md), [Gemma 4](docs/models/gemma4.md),
  [the `.basalt` file](docs/model-file.md), [file format changes](docs/basalt-file-changelog.md).
- **Quality:** [precision](docs/precision/index.md), [method](docs/precision/quality-suite.md).
- **Build and develop:** [building](docs/building.md), [adding a model](docs/architecture/adding-a-model.md), [community runs](docs/community.md),
  [changelog](docs/changelog/index.md), [contributing](CONTRIBUTING.md).

## Credits

- **Code:** [Strata](https://github.com/Niko1221/Strata), the project Basalt forks (MIT); [Infernix](https://github.com/Wallawalla47/Infernix)
  (Ian Ranson and contributors, Apache-2.0), whose kernels are adapted; [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)
  (MIT); and [NInfer](https://github.com/Neroued/ninfer) (Neroued and contributors, Apache-2.0), whose FP8, int8 and expert
  kernels are adapted. Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Models:** [Qwen](https://huggingface.co/Qwen), [DeepSeek](https://huggingface.co/deepseek-ai), [Tencent](https://huggingface.co/tencent) (Hy4-flash), Thinking Machines Lab (Inkling 2 Mini), [Baidu](https://huggingface.co/baidu) (ERNIE-5.5-Flash) and [Google](https://huggingface.co/google) (Gemma 4), under the licences on their cards;
  [Unsloth](https://huggingface.co/unsloth)'s GGUFs; [NVIDIA](https://huggingface.co/nvidia)'s NVFP4 checkpoints;
  [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4)'s NVFP4 27B (Apache-2.0); [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)'s DFlash 2 drafter.

Thank you to everyone who has [contributed](https://github.com/jesdga95/basalt/graphs/contributors) or
[sponsored](https://github.com/sponsors/jesdga95) the project.

## License

MIT, see [LICENSE](LICENSE).
