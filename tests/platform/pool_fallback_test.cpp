// tests/platform/pool_fallback_test.cpp - the CPU-testable parts of the gpu-mode pool fallback (briefs FB2, FB4):
// replace_arg_value, pool_fallback_decide, and save_start + restore_start_env on this process's own environment.
// No CUDA, no engine: the variables are just strings here. CPU only.
#include "basalt/platform/process.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("pool_fallback %-58s -> %s\n", what.c_str(), ok ? "ok" : "FAILED   <-- WRONG");
    failures |= !ok;
}

void env_set(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv((std::string(name) + "=" + value).c_str());
#else
    setenv(name, value, 1);
#endif
}

void env_unset(const char* name) {
#if defined(_WIN32)
    _putenv((std::string(name) + "=").c_str());
#else
    unsetenv(name);
#endif
}

bool env_is(const char* name, const char* value) {
    const char* v = std::getenv(name);
    return v && value && std::string(v) == value;
}

bool env_unset_now(const char* name) { return std::getenv(name) == nullptr; }
}  // namespace

int main() {
    using namespace basalt::platform;

    // ---- replace_arg_value: the parser's two-token form `--gpu-mode pool`
    const std::vector<std::string> plain = {"basalt-engine", "--serve", "--gpu-mode", "pool", "--model", "m.basalt"};
    check(replace_arg_value(plain, "--gpu-mode", "peer") ==
              std::vector<std::string>({"basalt-engine", "--serve", "--gpu-mode", "peer", "--model", "m.basalt"}),
          "the value after the flag is replaced");
    check(replace_arg_value(plain, "--no-such-flag", "peer") == plain, "an absent flag leaves argv unchanged");
    // only the exact flag token's following token is a value: a longer token that starts with the flag is not it
    const std::vector<std::string> tricky = {"e", "--gpu-mode-why", "x", "--gpu", "0", "--gpu-mode", "pool"};
    check(replace_arg_value(tricky, "--gpu-mode", "split") ==
              std::vector<std::string>({"e", "--gpu-mode-why", "x", "--gpu", "0", "--gpu-mode", "split"}),
          "only the exact flag's value is replaced, never a longer token's");
    const std::vector<std::string> trailing = {"e", "--gpu-mode"};
    check(replace_arg_value(trailing, "--gpu-mode", "peer") == trailing,
          "a flag standing as the last token leaves argv unchanged");
    const std::vector<std::string> twice = {"e", "--gpu-mode", "pool", "--x", "1", "--gpu-mode", "pool"};
    check(replace_arg_value(twice, "--gpu-mode", "peer") ==
              std::vector<std::string>({"e", "--gpu-mode", "peer", "--x", "1", "--gpu-mode", "peer"}),
          "every occurrence of the flag gets the new value");

    // ---- pool_fallback_decide: the gate's residency, the near fit, and what a fallback cannot fix
    // a small stand-in model: 16 experts, blobs of 64 MiB, so all*blob is well past the 256 MiB slack
    const int64_t all = 16;
    const int64_t blob = int64_t(64) << 20;
    const int64_t mib256 = int64_t(256) << 20;
    auto fit = [&](int64_t held0, int64_t held1, int64_t missing, int64_t pool_only, bool eligible) {
        PoolFit f;
        f.all = all;
        f.held0 = held0;
        f.held1 = held1;
        f.missing0_bytes = missing;
        f.pool_only0_bytes = pool_only;
        f.eligible = eligible;
        return f;
    };
    check(pool_fallback_decide(fit(all, all, 0, 0, true)) == nullptr, "both cards hold every expert: no fallback");
    check(pool_fallback_decide(fit(0, 0, all * blob, 0, false)) == nullptr,
          "not eligible: no fallback even when nothing fits");
    check(pool_fallback_decide(fit(all, all, 0, 0, false)) == nullptr, "not eligible even when both hold all");
    check(pool_fallback_decide(fit(all, 0, 0, 0, true)) && std::string(pool_fallback_decide(fit(all, 0, 0, 0, true))) == "split",
          "CUDA0 holds everything but CUDA1 not: split (peer would refuse)");
    check(pool_fallback_decide(fit(all, all - 1, 0, 0, true)) &&
              std::string(pool_fallback_decide(fit(all, all - 1, 0, 0, true))) == "split",
          "CUDA0 holds everything, CUDA1 one short: split");
    check(pool_fallback_decide(fit(0, all, all * blob, 0, true)) &&
              std::string(pool_fallback_decide(fit(0, all, all * blob, 0, true))) == "peer",
          "only the replica holds everything: peer");
    check(pool_fallback_decide(fit(all / 2, all / 2, (all / 2) * blob, 0, true)) &&
              std::string(pool_fallback_decide(fit(all / 2, all / 2, (all / 2) * blob, 0, true))) == "peer",
          "neither card holds everything: peer");
    // near fit: what CUDA0 misses still fits pool's extra card-0 room plus 256 MiB -> peer would likely refuse
    check(pool_fallback_decide(fit(all - 1, 0, blob, 0, true)) &&
              std::string(pool_fallback_decide(fit(all - 1, 0, blob, 0, true))) == "split",
          "near fit with no pool-only room: split");
    check(pool_fallback_decide(fit(0, 0, mib256, 0, true)) &&
              std::string(pool_fallback_decide(fit(0, 0, mib256, 0, true))) == "split",
          "missing exactly 256 MiB over nobody's room: split");
    check(pool_fallback_decide(fit(0, 0, mib256 + 1, 0, true)) &&
              std::string(pool_fallback_decide(fit(0, 0, mib256 + 1, 0, true))) == "peer",
          "one byte past the 256 MiB slack: peer");
    check(pool_fallback_decide(fit(0, 0, mib256 + 3 * blob, 3 * blob, true)) &&
              std::string(pool_fallback_decide(fit(0, 0, mib256 + 3 * blob, 3 * blob, true))) == "split",
          "missing exactly pool's room plus 256 MiB: split");
    check(pool_fallback_decide(fit(0, 0, mib256 + 3 * blob + 1, 3 * blob, true)) &&
              std::string(pool_fallback_decide(fit(0, 0, mib256 + 3 * blob + 1, 3 * blob, true))) == "peer",
          "one byte past pool's room plus 256 MiB: peer");

    // ---- save_start + restore_start_env on this process's own environment
    env_set("CUDA_VISIBLE_DEVICES", "A");          // known starting state, whatever the runner passed
    env_set("CUDA_DEVICE_ORDER", "PCI_BUS_ID");
    env_unset("CUDA_MODULE_LOADING");              // saved as unset, so the restore must unset it again
    const char* argv[] = {"pool_fallback_test", "--gpu-mode", "pool"};
    save_start(3, const_cast<char**>(argv));
    check(start_argv() == std::vector<std::string>({"pool_fallback_test", "--gpu-mode", "pool"}),
          "save_start keeps argv");
    env_set("CUDA_VISIBLE_DEVICES", "B");          // what select_gpus overwrites it with
    env_set("CUDA_DEVICE_ORDER", "FASTEST");
    env_set("CUDA_MODULE_LOADING", "LAZY");        // what startup.cpp sets
    restore_start_env();
    check(env_is("CUDA_VISIBLE_DEVICES", "A"), "restore_start_env puts CUDA_VISIBLE_DEVICES back");
    check(env_is("CUDA_DEVICE_ORDER", "PCI_BUS_ID"), "restore_start_env puts CUDA_DEVICE_ORDER back");
    check(env_unset_now("CUDA_MODULE_LOADING"), "a variable unset at save_start is unset again after restore");
    return failures ? 1 : 0;
}
