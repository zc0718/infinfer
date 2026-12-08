/**
 * bench_entry.c  –  Algorithm Benchmark Entry
 *
 * ============================================================
 *  HOW TO USE (algorithm engineer)
 * ============================================================
 *  1. Set MODULE_NAME to identify this build (e.g. "MyAlgo-v2.0").
 *  2. Include your algorithm header(s) below.
 *  3. Add static wrapper functions (one per test item).
 *  4. Add entries to bench_table[].
 *  5. Build with:  conan build . -pr:h profiles/<target>.profile
 *
 *  Everything else (linker script, descriptor, RAM init, timing)
 *  is handled automatically – do NOT modify below the separator.
 * ============================================================
 */
#include "core/het_bench_core.h"
#include <array>
#include <stdint.h>

// Include your algorithm headers here. This module benchmarks the library this
// repository ships, so the header is the library's own kernel contract.
#include <infinfer/kernel/kernel.h>

/* ============================================================
 * USER ZONE (algorithm engineer edits only this block)
 * ============================================================ */

constexpr const char *MODULE_NAME = "LibBench";
constexpr uint32_t BENCH_VECTOR_LEN = 128U;

namespace {
struct BenchState {
  std::array<float, BENCH_VECTOR_LEN> a;
  std::array<float, BENCH_VECTOR_LEN> b;
  std::array<float, BENCH_VECTOR_LEN> y;
};

BenchState &bench_state(void) {
  // Function-local static avoids cross-translation-unit state pollution
  static BenchState state = {};
  return state;
}
} // namespace

static void bench_prepare_input(void) {
  for (uint32_t i = 0U; i < BENCH_VECTOR_LEN; ++i) {
    bench_state().a[i] = (float)i * 0.25f;
    bench_state().b[i] = (float)(BENCH_VECTOR_LEN - i) * 0.5f;
    bench_state().y[i] = 0.0f;
  }
}

// The row the build would actually use, resolved once: asking the registry on
// every repetition would measure the lookup instead of the kernel. A tier that
// this build does not carry resolves to `scalar`, which is the point of the
// registry -- the benchmark measures the dispatched best, not a named body.
//
// 构建真正会用到的那一行，只解析一次：每次重复都去问注册表，量到的是查表而不是内核。本
// 构建没有的档位会解析到 `scalar`，这正是注册表的意义——基准量的是分发后的最优体，而不是
// 某个点名的主体。
static const infr_kernel_desc *bench_row(const char *name) {
  if (infr_kernel_init() != INFR_OK) {
    return nullptr;
  }
  return infr_kernel_find_best(name, INFR_DTYPE_F32, INFR_QUANT_NONE);
}

static int bench_case(const char *name, const infr_kernel_desc **slot, float expected) {
  // Resolved on the first repetition and kept: `infr_kernel_init` scans the tier
  // table, and paying for that inside every repetition would put the registry in
  // the number. The first call carries it, the harness repeats, so it amortises.
  //
  // 第一次重复时解析并留着：`infr_kernel_init` 要扫档位表，把它算进每一次重复等于让注册表
  // 出现在数字里。第一次调用承担它，而 harness 会重复，所以被摊掉。
  if (*slot == nullptr) {
    *slot = bench_row(name);
  }
  const infr_kernel_desc *row = *slot;
  if (row == nullptr || row->fn == nullptr) {
    return 0;
  }
  const void *inputs[2] = {bench_state().a.data(), bench_state().b.data()};
  void *outputs[1] = {bench_state().y.data()};
  if (row->fn(inputs, outputs, BENCH_VECTOR_LEN, nullptr) != INFR_OK) {
    return 0;
  }
  return bench_state().y[0] == expected;
}

static int bench_add_case(
    const void *const ctx) // NOSONAR: opaque ctx required by the pFunCase C ABI
                           // for cross-language binary compatibility.
{
  static const infr_kernel_desc *row = nullptr;
  (void)ctx;
  return bench_case("add", &row, bench_state().a[0] + bench_state().b[0]);
}

static int bench_sub_case(
    const void *const ctx) // NOSONAR: opaque ctx required by the pFunCase C ABI
                           // for cross-language binary compatibility.
{
  static const infr_kernel_desc *row = nullptr;
  (void)ctx;
  return bench_case("sub", &row, bench_state().a[0] - bench_state().b[0]);
}

static const Case bench_table[] = {
    // NOSONAR: must stay a C array - BENCHMARK_IMPLEMENTATION consumes it as a
    // C-compatible aggregate.
    BENCHMARK_CASE_IMPLEMENTATION("test_add_n128", nullptr, bench_add_case,
                                  BENCH_INITIAL_REPEAT),
    BENCHMARK_CASE_IMPLEMENTATION("test_sub_n128", nullptr, bench_sub_case,
                                  BENCH_INITIAL_REPEAT),
};

BENCHMARK_IMPLEMENTATION(MODULE_NAME, bench_table);
