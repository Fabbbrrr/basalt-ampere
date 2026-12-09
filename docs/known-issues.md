# Known issues on Ampere (sm_86)

Things this fork hits that do not happen on sm_90 and above. Each entry says what it looks
like, what was measured, what is ruled out, and what to do meanwhile. Read this before
chasing long context or a crash in the verify window.

---

## 1. `verify batch: layer N never rang (an illegal memory access)` with int8 KV and spec

**Status: fixed by configuration - `kv-resident` (below). Root cause in the code is still open.**

## Symptom

```
[server] error: engine reported verify batch: layer 23 never rang (an illegal memory access was encountered)
[server] warning: the engine exited (code 1) ... (the next request restarts it)
```

The engine exits and every following request repeats it. `never rang` is a host watchdog:
the verify window's graph is launched, the CPU spins on a per-layer sequence counter, and
when `cudaStreamQuery` returns an error before the ring arrives the message reports
whatever CUDA said (`src/models/qwen4exp/decode/verify/batch_execution.cpp:140`, launch
`:154`, poll `:184-196`). **The layer named is the first ring that did not arrive, not the
kernel that faulted** - QSA layers are `layer % 4 == 3`, and the observed reports (21, 23,
33, 37) all sit two above a QSA layer.

## Where it fires (sm_86, ampere port)

2x RTX 3090, `gpu-mode split`, Qwen4-35B-A3B abliterated UD-Q4_K_XL, `spec 8`.

- **max-context 393216, kv int8:** 3 of 3 requests failed, about 5 tokens in, after a clean
  332k-370k prefill (9,257-9,874 tok/s - prefill itself is fine).
- **max-context 262144, kv int8:** an ordinary chat session failed. A cold request at
  139,339 tokens completed (7,830 prefill, 217.9 decode, acc 74%); the **cache-warm
  continuation** (`139627/139454c`) died after 50 tokens.

So this is **not** a long-context bug: it is attention depth (roughly 100k+) with int8 KV
and `spec > 0`. Anyone reaching for a bigger context will meet it, and so will anyone
having a long conversation at the default.

## Workaround that works: `kv: q4_0`

| ctx | kv | prompt | prefill | decode | acc | result |
|---|---|---|---|---|---|---|
| 393216 | int8 | 332,713 | 9257 | 33.9 (5 tok) | - | IMA, 3/3 |
| 393216 | int8 | 332,713 | 9175 | 47.4 | - | completes with `spec 0` |
| 393216 | q4_0 | 332,713 | 5956 | 109.3 | 35% | completes |
| 393216 | q4_0 | 354,781 | 5871 | 150.3 | 66% | completes |
| 524288 | q4_0 | 368,753 | 5938 | 91.5 | 57% | completes |
| 262144 | q4_0 | 113,908 | 5217 | 91-128 | 57% | completes, cold and 2 cache-warm |
| 1048576 | q4_0 | 769,562 | - | 0 (tg=0) | - | IMA at layer 37 |

q4_0 halves the KV arena (1.7 + 2.2 GiB at 262144 against 2.8 + 3.6), so the same budget
holds deeper. 1M is still unreachable; the wall sits between 524288 and 1048576 (655360 and
786432 untested).

## Ruled out

- **Adaptive tier:** `adapt-swaps 0` + `adapt-every 0` still faults.
- **Resident experts:** turning them off still faults.
- **Memory:** KV at 393216 is 5.3 + 4.2 GiB of 48; the load is clean; the 1M arena is 15.2 GiB.
- **Plain decode at depth:** `spec 0` at 393216 completes (9,175 prefill / 47.4 decode, key recalled).
- **Power-of-two buffer:** no buffer or index in the decode QSA chain is sized at 2^18; both
  contexts already take `block_topk_wide_kernel` (`kernels/qsa_select.cu:1382-1398`, `:579`).
  The only 262144 cap is the DMTP drafter (`load/weights.cpp:68-77`, `load/sessions.cpp:505`),
  whose rings wrap modularly (`kernels/cuda/dense_ops.cu:612`) and which a layer split disables.
- **Elastic-KV page backing:** the `spec 0` arm reads the same pages for the same prompt and completes.
- **Upstream fix:** nothing in `decode/verify` after 037047cb9 except 47300561f (MXFP8,
  Blackwell). Upstream issue #76 has the same message but is a different bug, already fixed
  here (e18f42f, `dm_warm` by value).

## Unproven suspects

1. **sm_86-only top-k.** `topk_cluster_launch` refuses `major >= 9`, so Ampere runs
   `block_topk_wide_kernel` - the one decode kernel that differs from sm_90+. Reading it,
   writes stay inside `cap_ = 2051`; no overrun found by inspection.
2. **GDN record specialization.** `decode/verify/record_gdn.cpp:92-102` compiles the plain
   `dec_gdn_rec` under `BASALT_CUDA_CC < 900` (ignoring `segb_`, with `ra.o = v_.y_` at
   `:130`), while the guard at `:90` lets batch windows with `n > kVerifySegMaxT` take it.

## Next step

`compute-sanitizer --tool memcheck` on the engine at depth to name the kernel, or build one
arm that forces the segmented GDN path and one that forces the cluster top-k, and see which
removes the fault.

Full measurements and the isolation run-by-run: `docs/ampere-results.md`.

## Prior art: cooperdk/basalt (mixed-gpu)

The only public Basalt fork doing Ampere work is `cooperdk/basalt`, branch `mixed-gpu`
(referenced in upstream issue #398). Read its `README-peer-cards.md` before assuming a
sibling solved this.

It does **not** run the main path on an older card. It makes an Ampere (sm_86) or Ada card
an **expert-tier peer** beside a Blackwell main card (`-DPEER_AMPERE=ON`), and says plainly
why the other direction is unfinished:

> The main card is still Blackwell. Nothing here changes that. Five files on the main path
> use sm_90+ features with no fallback - thread-block clusters in `src/kernels/cuda/dense_ops.cu`,
> raw mbarrier PTX in `src/models/qwen4exp/kernels/hc_fused.cu`, `cp.async.bulk.prefetch` in
> `qwen4exp/kernels/verify_kernels.cu`, and TMA pipelines in `src/prefill/fp8_gemm.cu` and
> `src/prefill/fp4_dense.cu` - so an older main card needs real alternative implementations,
> not a build flag.

That list is the exact surface this fork had to reimplement, and the verify-window fault
above lives on it. Two of the five were checked against their note and are correctly guarded
here: `verify_kernels.cu:495` compiles the bulk prefetch out below CC 90 and still reads the
data through `__ldcg`, and `hc8_gr_read_multi` returns false below CC 90 (`hc8_gr.cu:317`)
with the draft loader keeping bf16 copies (6501a3dbd). So there is no missed upstream-of-fork
fix to import: the configuration simply is not supported by anyone else, and the int8-KV
verify fault is part of that unsupported surface.

Worth taking from them: their peer build proves Ampere kernels can be compiled and exercised
on the expert tier, and their head-split finding (`q5k_head ... no kernel image`) is the same
class of mistake - a kernel list that omits the older architecture - so any new sm_86 kernel
should be added to every head/attention dispatch list, not just the main one.

### Resolution: it is a VRAM-budget fault, and `kv-resident` fixes it

Three KV types failed at different depths, and the depths ordered exactly with the size of
the KV arena: int8 at ~139k tokens, fp16 at ~194k, q4_0 surviving past 368k. A corruption
bug would not obey that ordering; a memory budget does. The elastic KV arena grows on
demand from free VRAM, and the verify window's graphs and scratch need a fixed reservation
that this growth does not honour - so the deeper the context, the narrower the room, and the
first victim is the speculative verify window.

Capping how much of each layer's KV stays in VRAM fixes it at int8 quality:

```json
{ "models": [{ "model": "...", "kv": "int8", "kv-resident": 65536, "max-context": 524288 }] }
```

`kv-resident` keeps that many cells of each attention layer in VRAM and the whole K/V in
pinned RAM, streaming the rest. Measured with `kv: int8`, `kv-resident: 65536`, `spec 8`:

| max-context | prompt tokens | prefill tok/s | decode tok/s | acc | result |
|---|---|---|---|---|---|
| 262144 | 141,460 | 7224 | 133.6 | 100% | completes |
| 262144 | 194,240 | 8152 | 164.9 | 100% | completes |
| 393216 | 309,825 | 7784 | 111.9 | 57% | completes |
| 524288 | 427,710 | 8380 | 132.5 | 83% | completes |
| 1048576 | 675,254 | 9012 | 63.8 | 14% | completes |

Every one of these depths crashed without it. Note the prefill never degrades - 7.2k-9k
tok/s even at 675k tokens - so the long-context reading path was always sound; only the
drafter's window was starved.

**This is a workaround, not the bug fix.** The code should reserve the verify window's arena
before letting the KV arena grow, or size the growth against actual free VRAM minus that
reservation, and say so in the log. Until then `kv-resident` is the supported way to run a
long context on this fork, and a config without it will crash again the moment a
conversation reaches the depth its KV type permits.

Recommended defaults, in this fork: `kv: int8` with `kv-resident: 65536` at 524288 context
(the measured sweet spot: 8,380 prefill / 132.5 decode at 428k depth). 1048576 works but
decode falls to ~64 tok/s at 675k depth, and acceptance drops to 14%.
