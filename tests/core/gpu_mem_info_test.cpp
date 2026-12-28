// tests/core/gpu_mem_info_test.cpp - an integrated GPU's free memory as a plan may spend it (CPU only: the arithmetic of
// integrated_free_bytes, no GPU, no file).
#include "basalt/core/gpu_mem_info.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>


using namespace basalt::core;
namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
uint64_t gib(double g) { return (uint64_t) (g * 1073741824.0); }
}

int main() {
    const size_t total = (size_t) gib(119.7);
    // after a large file read: the runtime reports MemFree, the page cache is reclaimable
    check(integrated_free_bytes((size_t) gib(8), total, gib(115)) == (size_t) gib(115), "page cache counts as free");
    // a cgroup limit below MemFree: the room under the limit is the bound, not the runtime's larger reading
    check(integrated_free_bytes((size_t) gib(112), total, gib(96)) == (size_t) gib(96), "a cgroup limit lowers free memory");
    check(integrated_free_bytes((size_t) gib(112), total, gib(1)) == (size_t) gib(1), "a full cgroup leaves little free");
    // never more than the pool's total
    check(integrated_free_bytes((size_t) gib(100), total, gib(200)) == total, "at most the total");
    // no host reading: the runtime's own, at most the total
    check(integrated_free_bytes((size_t) gib(8), total, 0) == (size_t) gib(8), "no host reading keeps the runtime's");
    check(integrated_free_bytes((size_t) gib(200), total, 0) == total, "the runtime's reading at most the total");
    // WDDM spendable cap (adopted from Nevern1y/Basalt-Ampere-Next): spendable = min(cuda free, DXGI local room, physical free)
    check(gpu_budget_cap((size_t) gib(20), UINT64_MAX) == (uint64_t) gib(20), "no DXGI cap keeps cuda free");
    check(gpu_budget_cap((size_t) gib(20), gib(5)) == (uint64_t) gib(5), "a lower DXGI local room caps spendable VRAM");
    check(gpu_budget_cap((size_t) gib(5), gib(20)) == (uint64_t) gib(5), "a higher DXGI room never raises cuda free");
    check(gpu_budget_cap((size_t) gib(5), gib(20), gib(3)) == (uint64_t) gib(3), "physical free lowers the cold placement ceiling");
    check(gpu_budget_cap(0, UINT64_MAX) == 0, "no cuda free means no spendable room");
    std::printf("gpu_mem_info_test: %d checks passed\n", checks);
    return 0;
}
