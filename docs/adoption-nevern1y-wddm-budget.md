# Adopted: WDDM/DXGI spendable VRAM budget (from Nevern1y/Basalt-Ampere-Next)

2026-12-28, branch `adopt-nevern1y-budget` (`c997f99f9`), base `ampere-mainline` (`9ec06965e`).

## What

- `include/basalt/core/gpu_mem_info.hpp` — `gpu_spendable_room`, `gpu_spendable_mem_info`,
  `gpu_placement_budget`, `gpu_room_for`, `gpu_budget_cap`, `GpuBudget`.  On Windows the spendable
  figure is `min(cudaMemGetInfo free, DXGI_MEMORY_SEGMENT_GROUP_LOCAL Budget - CurrentUsage)` via
  `platform::pin_budget(..., local=true)`.  `gpu_mem_info` no longer lets NVML raise a discrete card's
  free reading (the NVML-minus-runtime gap on a WDDM desktop is the paging fallback); NVML only lowers
  the cold-placement ceiling (`gpu_placement_budget`).  `integrated_free_bytes` is unchanged.
- `include/basalt/platform/memory.hpp`, `src/platform/memory.cpp` — `pin_budget` gains
  `bool local=false, uint64_t* current_usage=nullptr, uint64_t* segment_budget=nullptr`; the local
  segment returns its headroom.
- Budget queries in `qwen4exp` (cache shrink/expand, layer plan, session and MTP fits, KV arena, prompt
  staging, qfn read/solo, peer-card room, prefill warm fits) call `gpu_spendable_mem_info`.  Reports
  and error text still call `gpu_mem_info`.
- `load/resident_plan.cpp` — on Windows with total VRAM <= 12.8 GB an auto prefill chunk is capped at
  4096 tokens (WDDM desktop guard).  No effect on 24 GB cards.
- `tests/core/gpu_mem_info_test.cpp` — 5 new `gpu_budget_cap` checks (11 total).

## Measured on lai (2x RTX 3090, QFN pack, kv int8, spec 8, ctx 262144)

- Placement with the cap on: cuda0 21.0 GiB (was 21.7), cuda1 21.6, ram 24.4; 668 experts on SSD
  (was 495, +0.3 GiB); load 57.1 s (was 58.0 s).
- 110 K prompt, greedy: prefill 2694 -> 2629 tok/s (inside run-to-run spread), decode 103.6 -> 104.4;
  2 K prompt prefill 479 -> 475.  No regression beyond noise.
- 139 K cold and cache-warm repeat completed on both builds; no `never rang` fault.

Full write-up with the A/B table and rollback: `local-ai/docs/basalt-nevern1y-adoption.md`
(on lianli) / `C:\Users\lai\Documents\workspace\` copy.

Rollback: `git checkout ampere-mainline` + restore
`C:\Users\lai\Documents\workspace\basalt-mainline-bin-backup-20261228\basalt.exe`
(sha256 55458DDB…1400); new binary kept as `bin\basalt.exe.adopt-nevern1y` (1F472B69…E535).
