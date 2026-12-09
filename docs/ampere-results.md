# sm_86 port benchmark summary â€” lai, 2x RTX 3090 24 GB, 64 GB RAM (2026-12-09)

Branch `ampere-mainline` (Fabbbrrr/basalt-ampere): upstream 037047cb9 + sm_86 port + dense_tc block path
+ drafter fixes + Qwen4 MTP support. Harness: `basalt-ampere-ab\ab_bench.py`, unique ~100k-token prompt,
4096-token cap, ARCHIVE-KEY recall as a correctness check.

## Measured at 262144 context (all on this box)

| model / pack | spec | prefill tok/s | decode tok/s | notes |
|---|---|---|---|---|
| Strata, Qwen3.8 orca IQ4_XS | 4 | 1902 | 113.1 | reference engine |
| Qwen3.8-FN IQ4_XS, old ampere-3090 branch | 8 | 535 | 82.8 | old tree |
| Qwen3.8-FN UD-IQ4_XS, drafter broken | 8 | 2598 | 28.3 | acc=0% (NaN draft layer) |
| Qwen3.8-FN UD-IQ4_XS, drafter fixed | 8 | 2269 | **125.9** | acc 70/78% |
| Qwen3.8-FN UD-IQ4_XS | 0 | 2758 | 61.6 | |
| **Qwen4-35B-A3B UD-Q4_K_XL** | 0 | 9180 | 98.4 | 41.2 GiB placed, KV 3.6+2.4 GiB |
| **Qwen4-35B-A3B UD-Q4_K_XL** | 8 | 8598 | **157.8** | acc 62%, dl 2.2 (verified) |
| Qwen4-35B-A3B UD-Q4_K_XL | 8 | 8551 | 242.6 | acc 77%, dl 4.5 (agent run, different content) |

Decode at spec 8 varies with draft acceptance on the generated text: 62% acceptance gave 157.8,
77% gave 242.6. Prefill pays ~6-8% for the drafter's prompt pass.

## Packs

- `Qwen3.8-FN-UD-IQ4_XS.basalt` â€” official v2, 90.9 GiB. Needs the v2 reader backport.
- `Qwen4-35B-A3B-UD-Q4_K_XL.basalt` â€” 35.45 GiB, converted from `unsloth/Qwen4-35B-A3B-GGUF` with
  `--compat-bf16`. block_count 40 (the converter's `drop_nextn` strips llama.cpp's 41st nextn block;
  the community ildargiv pack shipped 41 and is unloadable). Carries `mtp/dense`, `mtp/experts`,
  `mtp/draft_vocab`.

## Engineering findings worth keeping

- Upstream went Blackwell-only 2026-10-06 (`ab28b7e22`); main card must be sm_120 upstream today.
  Our port is deliberately outside their supported boundary (open issue 1947).
- Two real bugs found by measurement, not reading:
  - GDN prompt-chunk deadlock: `__syncwarp()` inside `if (threadIdx.x == 0)` (`gdn_prompt.cu:505-518`).
  - Drafter NaN: `hc8_only()` returned true unconditionally (`hc_fused.cu:1859`) while the only reader of
    the 8-bit copies is a cluster kernel the port refuses -> all draft logits zero, 0% acceptance.
  - `dense_tc` `__trap()` stub was selected below sm_90 because the support predicate ignored arch.
- Qwen4 needed no new kernels: the existing sm_86 int4 path ran it once the pack was correct.
- Converter generalisation for Qwen4 MTP (`60690ef27`): `Mtp` now derives H/FF/NE from the manifest's
  expert shapes; `MtpGguf`/`open_mtp` read llama.cpp next-n GGUFs (eh_proj split, hc_* splits,
  interleaved gate/up experts into the Q2_0 blob layout).

## Box notes

- `cmake` is only in `F:\Strata-kit\.venv\Scripts`. Downloads/servers launched from a WMI-detached
  parent stall; run them in a live ssh session with output redirected.
- `$env:` and quoted globs do not survive bash -> ssh -> PowerShell (cost two failed downloads).
- GPUs sit on PCIe Gen4 **x4**: harmless at decode (35 MB/s observed, pcie=0.0%), but it caps load and
  RAM-tier streaming near 6.5 GB/s.

## 2026-12-09 â€” uncensored pack, and why the drafter is not optional

A third pack was built for this box: **Qwen4-35B-A3B abliterated, UD-Q4_K_XL**
(`SC117/Qwen4-35B-A3B-abliterated-UD-GGUF`), converted with the current converter and
`--sections-from` the original Qwen4 pack so it inherited `mtp/dense`, `mtp/experts` and
`mtp/draft_vocab`. 18 sections, 35.455 GiB, `block_count` still 40, sha256 verified
before and after the move to the model disk.

| model (262144 ctx, ~100k prompt) | spec | prefill tok/s | decode tok/s | acceptance |
|---|---|---|---|---|
| **Qwen4 abliterated Q4_K_XL** | 8 | **8547** | **254.8** | 81% (dl 4.9) |
| Qwen4 base Q4_K_XL | 8 | 8598 | 157.8-242.6 | 62-77% |
| Qwen4 base Q4_K_XL | 0 | 9180 | 98.4 | - |
| Qwen3.8-FN IQ4_XS | 8 | 2269 | 125.9 | 70-78% |
| Qwen3.8-FN IQ4_XS | 0 | 2758 | 61.6 | - |

Two findings worth keeping:

1. **A pack without an `mtp` section is a downgrade, not a variant.** The same weights
   at `spec 0` decode at roughly half the rate (98.4 vs 254.8 on this model, 61.6 vs
   125.9 on Qwen3.8). When converting a new quant of an existing base, always pass
   `--sections-from` a pack that already carries the drafter, and check `acc=` in the
   serve log afterwards - `acc=0%` means the drafter is dead, not that the model is slow.
2. **Acceptance is a property of the weights, not a fixed number.** The abliterated pack
   accepts 73-81% on prose but 53-55% on a short factual reply, which moves decode
   between ~130 and ~255 tok/s. Quote the acceptance figure with any decode number.

## Running mode used here

The server runs `--lan-only` (the fork's trusted-LAN mode: every interface, no API key,
an explicit LAN-only log line instead of the unauthenticated warning) on port 8080,
`spec 8`, int8 KV, 262144 context, one slot, `ple-io ram`, resident budget 24 GiB.
The host's local-ai manager owns it as a first-class backend and starts it at logon.

## Long context above 262144: the verify window faults (open)

At single-slot `max-context 393216` the pack loads and prefills correctly - a
332,713-token prompt ran at 9,175-9,874 tok/s with the archive key recalled
(`hit=99-100%`) - and then decode dies within about five tokens:

```
[server] s1 done  pp=332713/0c 35.9s 9257t/s  tg=5 33.9t/s  end=error  hit=100.0%
basalt serve: error: adaptive tier sync: an illegal memory access was encountered
[server] warning: the engine exited (code 1) after it reported: verify batch: layer 24 never rang
                  (an illegal memory access was encountered)
```

Isolation, all at context 393216 with the same 332,713-token prompt:

| arm | result |
|---|---|
| `spec 8`, adaptive tier on, resident experts on | IMA, `tg=5` |
| `spec 8`, adaptive tier on, resident experts **off** | IMA at the same point |
| `spec 8`, adaptive tier **off** (`adapt-swaps 0`, `adapt-every 0`) | IMA at the same point |
| `spec 0`, otherwise default | **completes**: 9,175 prefill, 47.4 decode, `hit=99.4%`, `end=length` |

So this is not memory and not the adaptive tier: KV at 393216 is 5.3 + 4.2 GiB of
48 GiB, the arena's ceiling is 786432 cells, and the load is clean. The fault is in
the speculative verify window, and it needs both a context above 262144 and `spec > 0`.

`never rang` is a host watchdog message, not the fault itself. The window's graph is
launched and the CPU spins on a per-layer sequence counter; when `cudaStreamQuery`
returns an error before the expected ring, the message reports whatever CUDA said
(`src/models/qwen4exp/decode/verify/batch_execution.cpp:140`, launch at `:154`, the
poll loop at `:184-196`). So the illegal access happens in the graph, before that
layer's ring.

Two sm_86-only paths are the suspects, neither proven:

1. **Top-k selection.** `topk_cluster_launch` refuses `major >= 9`, so Ampere runs
   `block_topk_wide_kernel` - the one decode kernel whose implementation differs from
   sm_90 and above. Reading it, the write stays inside `cap_ = 2051` cells; no overrun
   was found by inspection.
2. **GDN record specialization.** `src/models/qwen4exp/decode/verify/record_gdn.cpp:92-102`
   compiles the plain `dec_gdn_rec` when `BASALT_CUDA_CC < 900`, which ignores `segb_`
   (and `ra.o = v_.y_` at `:130`), while the guard at `:90` lets batch windows with
   `n > kVerifySegMaxT` take that path.

Upstream has nothing for this in the verify path after our fork point: the only
commit touching it is 47300561f (MXFP8 routed experts, Blackwell). The nearest
upstream issue with the same message (#76) is a different bug that is already fixed
here (e18f42f, `dm_warm` takes its args by value).

Next step if this is taken up: run the engine under `compute-sanitizer` at 393216 with
a ~300k-token prompt to name the kernel, or build one arm that forces the segmented GDN
path and one that forces the cluster top-k, and see which removes the fault.

Until then the running choice is **262144**, which is stable at 8547 prefill / 254.8
decode. A larger context is reachable today only with `spec 0`, which costs decode
(47 tok/s measured at 332k) - not a trade worth making.

### Follow-up: reading the layer numbers, and one lead ruled out by measurement

Two corrections worth keeping, both from reading the code against the measurements.

**The layer number in the message is the first ring that did not arrive, not the faulting
kernel.** The CPU spins on a per-layer counter and can already be past the layer that
faulted, so the report is typically one or two layers late. QSA layers are `layer % 4 == 3`
(`include/basalt/models/qwen4exp/decode/layout.hpp:30,84`), so the observed reports at
layers 21 and 33 are exactly +2 above QSA layers 19 and 31: the fault is most likely in a
**QSA layer**, not in the GDN layer the message names.

**A clean negative on the power-of-two hypothesis.** There is no buffer or index in the
decode QSA chain sized or masked at 2^18. `idx_block = 4`, `kTopkMaxCells = 32768`
(`kernels/qsa.hpp:279`), and both 262144 and 393216 are already past the register top-k
kernel's 33,792-block cover, so both contexts take the same `block_topk_wide_kernel`
(`kernels/qsa_select.cu:1382-1398`, `:579`) with `per` 65 vs 97 - no fixed bound crossed.
The only 262144 cap in the tree is the **DMTP drafter**, clamped at
`min(max_context, 262144)` (`load/weights.cpp:68-77`, `load/sessions.cpp:505`); its rings
wrap modularly (`kernels/cuda/dense_ops.cu:612`), so past that cap it drafts badly rather
than faulting - and DMTP is disabled under a layer split anyway, which is what this box
runs.

**The elastic-KV page-backing lead does not survive the test.** The suggestion was that a
page selected but never backed reads unmapped VRAM. The `spec 0` arm above reads exactly
the same KV pages for the same 332,713-token prompt and completes, so the KV backing is
sound at this context. That leaves the verify window's own rows as the lead: the fault
needs `spec > 0`, a context above 262144, and it lands in a QSA layer.

The next experiment is therefore cheap and decisive: at 393216 with `spec 8`, send a
*short* prompt. If it faults, something is sized from `max-context` and the search is in
the window's allocation; if it survives, the fault needs attention depth past 262144 and
the search is in the QSA verify kernel at that depth.

### Correction: the fault needs int8 KV, not just spec - and q4_0 buys the context

The isolation table above is true but incomplete: `spec 0` was not the only arm that
survives. Reading the historical serve logs turned up a 393216 run that completed with
the drafter on, and the difference was the KV type:

| ctx | kv | spec | prompt | prefill | decode | acc | result |
|---|---|---|---|---|---|---|---|
| 393216 | int8 | 8 | 332,713 | 9257 | 33.9 (5 tok) | - | IMA, 3 of 3 |
| 393216 | int8 | 0 | 332,713 | 9175 | 47.4 | - | completes |
| **393216** | **q4_0** | **8** | **332,713** | **5956** | **109.3** | 35% | **completes** |
| 393216 | q4_0 | 8 | 354,781 | 5871 | 150.3 | 66% | completes |
| **524288** | **q4_0** | **8** | **368,753** | **5938** | **91.5** | 57% | **completes** |
| 1048576 | q4_0 | 8 | 769,562 | - | 0 (tg=0) | - | IMA at layer 37 |

So the faulting combination is **int8 KV with `spec > 0` above 262144**, not speculation
alone: q4_0 KV halves the arena (3.2 + 2.5 GiB at 393216 against 5.3 + 4.2) and the same
prompt runs with the drafter intact. Everything still recalls the archive key
(`hit=100%`), so the content is being read correctly in every arm.

The ceiling is real though: 524288 works at a 368,753-token prompt, and 1048576 dies at
layer 37 on a 769,562-token prompt (`tg=0`, KV 8.6 + 6.6 GiB). The wall is somewhere between them and was not
pinned down - 655360 and 786432 are untested.

What this means in practice:

| choice | context | prefill at that depth | decode at that depth |
|---|---|---|---|
| int8, 262144 (current default) | 262144 | 9673 at 217k | 104.5 at 217k |
| q4_0, 393216 | 393216 | 5956 at 332k | 109.3 at 332k |
| q4_0, 524288 | 524288 | 5938 at 368k | 91.5 at 368k |

Decode at depth is not the penalty people expect - 90-110 tok/s holds at 330-370k depth
either way, and the 262144 default falls to 104.5 by 217k on its own. What q4_0 costs is
**prefill** (9,673 to ~5,950 at comparable depth) and KV precision (4-bit keys against
8-bit). Note also that acceptance falls with depth in every configuration: 81% at 100k,
22-57% at 217-370k.

If a larger context is wanted, `q4_0` at 393216 or 524288 is the configuration that works
today, at the cost of those 4-bit keys; int8 stays at 262144 until the verify window is
fixed.

### The fault is not a long-context bug: it fires at 262144 as well

A normal pi session at the default 262144 hit the same crash, which corrects the framing
above. The pattern was:

```
[server] s1 done  pp=139339/0c      17.8s 7830t/s tg=116 217.9t/s acc=74% end=stop
[server] s1 done  pp=139627/139454c  0.4s        tg=50  end=error  hit=100.0%
```

A cold request at depth was fine; the **cache-warm continuation** at the same depth died
50 tokens in. So the trigger is `int8 KV` + `spec > 0` at attention depth (roughly 100k+),
with prompt-cache reuse in the mix - not `max-context` above 262144. Everything below
still holds, but read "above 262144" as "deep enough", and expect it on ordinary chats.

**Running config changed to `kv: q4_0` at 262144.** The same three requests (cold, then two
cache-warm repeats) all complete with q4_0: 5,206-5,217 prefill, 91-128 decode, 57%
acceptance, key recalled each time. q4_0 also halves the KV arena (1.7 + 2.2 GiB against
2.8 + 3.6 at 262144), which is why it dodges the fault: deeper contexts then fit the same
budget.

The int8 configuration is kept as `F:\Basalt\basalt-q4int8.json` (`local-ai -BasaltModel
q4int8`) for the day this is fixed. Anyone reproducing the crash should start from that
file, not from the default.
