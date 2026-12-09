# Backports tried on ampere-3090 (Dec 2026)

Branch `ampere-backports`, based on `ampere-3090` at `499543df9`.
Upstream reference: `jesdga95/basalt`.

Three upstream changes were examined. One is on the branch as a faithful
backport, one was measured on this box and rejected, one has no counterpart
here. Read the section heads before using any of it.

## Kept: the Q6_K head rescores every row above its column's bound (bc22be06f)

Ported as-is: `src/kernels/cuda/q6k_head.cu` matched upstream's pre-image, so
the commit applied without a code conflict. The old kernel listed the rows to
rescore in one 65,536-entry list shared by all of the window's columns; each
rescoring block now lists and rescores its own rows, so a column's logits do
not depend on the other columns. The select kernel and the 256 KiB global list
are gone. `tests/kernels/q6k_vhead_parity.cpp` came with the commit.

Upstream's doc file `docs/precision/two-stage-head.md` does not exist on this
branch; that hunk was dropped.

## Kept: the mid chain takes windows of up to eight rows below 160 SMs (9e9eeb1a7)

Ported, with two adaptations: `verify` lives in one `src/core/verify.cpp` here,
so `mid_max_t_` is set beside `fin_blocks_` and gates the `MidChainArgs`
condition there, and the init loop drops upstream's `mkb_word` symbol copy,
which this branch does not have.

**It is inert on a 3090.** The engine logs
`mid_chain: device not covered (82 SMs ... 96 B optin smem; need 16, 101376)`:
`k_mid`'s body is compiled only for `__CUDA_ARCH__ >= 900`, so the 82-SM card
takes the unfused kernels whatever `mid_max_t_` says. The 5..8-row window only
reaches the mid chain on an sm_90 card with fewer than 160 SMs (H100, L40).

## Measured and rejected: the single-card chunk cap (1189d31a5)

Not on this branch. The upstream win (+25.9% 32K, +24.9% 128K, +37.2%
32K-after-128K prompt tok/s) is a longer prompt chunk on a 5090. This box is
slower per streamed byte: the engine's own PCIe probe here reports **6.5 GB/s
host->device**. A zero-code probe on the unpatched tree (`499543df9`), same
pack, same flags, only `--prefill` given:

| prompt (tokens) | chunk 8192 | chunk 32768 |
| --- | ---: | ---: |
| 32767 | 464.02 tok/s (4 chunks) | 362.20 tok/s (1 chunk) |
| 131071 | 507.74 tok/s (16 chunks) | 418.57 tok/s (5 chunks) |

Engine-reported figures for the same runs: 469.1 / 425.8 and 509.7 / 438.9
tok/s. The larger chunk is 22% slower at 32K and 18% slower at 128K here, the
opposite sign to upstream.

The backport also raises the default from 32768 to 65536. Built and measured:
the patched tree reads a 32767-token prompt as one chunk at 371.73 tok/s
against the unpatched default's 362.20 tok/s, a difference inside run-to-run
noise, so the change buys nothing on this branch and trends the wrong way.
A smaller chunk (8192) is where the headroom is on this box; that is a tuning
change, not a backport, and was not made.

Run flags for all of the above: `--gpu 0,1 --resident-experts --kv int8
--expert-cache auto --ram-guard-gib 2`, engine defaults otherwise, prompts from
random token files of 32768 and 131072 ids. No `--resident-budget-gib`: the RAM
copy was whatever the engine sized (17.2 GiB in these runs).

## The verify-window difference this branch still has

Greedy decode of the same 64 tokens with the conv fixture, unpatched tree:

- `--spec 2`: `760 5839 ... 321 836 16045 5638 17120 ...`
- `--spec 7` and `--spec 8`: `760 5839 ... 321 795 7091 13 417 ...`

They part at token 27. With both commits above applied, all three runs give
exactly what the unpatched tree gave, width for width: the head fix changes no
token at these widths on this pack, and the mid-chain change cannot run here.
**The bug is not fixed on this branch by these two commits.** The 4-row
boundary that 9e9eeb1a7 describes is the likely place to look (the unfused
output projection's layout above four rows), but that was not isolated here.

`--spec 1` is refused by this tree in generate mode (`--spec T (T >= 2`)`, so
width 2 is the narrow case in the table; `--spec 0` needs `--serve`.

## Not ported: the single-budget RAM complement (upstream issue 1587)

`plan_cache_complement` does not exist at `499543df9`. Its predecessor is
`FileExpertSource::pin_cache_complement` (`src/core/expert_source.cpp:781`)
with `detail::choose_resident_room` (`:186`), and it has the same shape: the
spare places for the adaptive swaps (`spare_bytes`, `:902`) shrink the pack's
budget (`:922` -> `:189`), then are appended to it (`:934`). `what_fits`
exists (`:826`) but is not consulted there, so upstream's one-line
`what_fits ? 0 : spare_bytes` does not apply as written.

The decode A/B on this branch (`499543df9`, UD-IQ4_XS, 8192 context, 64 tokens
greedy, `--spec 2`, no RAM budget so the copy is 43.06 GiB and all decode
expert reads come from RAM, zero file reads in both runs):

| adaptive swaps | decode | swaps logged |
| --- | ---: | --- |
| on (`--adapt-every 4`, the default) | 15.04 tok/s | 960 experts, 36.95 ms/round |
| off (`--adapt-every 0`) | 28.62 tok/s | - |

Turning the adaptive tier off nearly doubles decode on this configuration, so
the decode-path cost the upstream issue describes is real here. It does not
yet say which of the two costs it: the swaps' 37 ms/round is larger than a
decode round, and the pack shrink at `:922` was not isolated. The one-line patch
was therefore not applied and not pushed; the next measurement is patched vs
unpatched with the one-liner in, decode tok/s only.

`--max-running` does not exist on this branch either (it is a later server
flag); slots here are `--slots`/`--batch`.
