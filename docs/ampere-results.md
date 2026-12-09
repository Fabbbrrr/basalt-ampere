# sm_86 port benchmark summary — lai, 2x RTX 3090 24 GB, 64 GB RAM (2026-12-09)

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

- `Qwen3.8-FN-UD-IQ4_XS.basalt` — official v2, 90.9 GiB. Needs the v2 reader backport.
- `Qwen4-35B-A3B-UD-Q4_K_XL.basalt` — 35.45 GiB, converted from `unsloth/Qwen4-35B-A3B-GGUF` with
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
