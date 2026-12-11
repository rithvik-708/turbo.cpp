// include/turbo/core/repro_bugs.hpp
// REPRO BRANCH ONLY: re-injects historical bugs so the "gibberish" output can be
// reproduced on demand. Enable with a comma-separated env var, e.g.
//   TURBO_BUG=rope            RoPE rotates (i, i+d/2) pairs instead of adjacent (2i, 2i+1)
//   TURBO_BUG=ropefreqs       ignore rope_freqs.weight (Llama-3.1/3.2 long-context factors)
//   TURBO_BUG=pretok          Llama-3 BPE without the pre-tokenizer split (merges cross words)
//   TURBO_BUG=rope,pretok     combine several
#pragma once
#include <cstdlib>
#include <cstring>
#include <iostream>

namespace turbo {

inline bool repro_bug(const char *name) {
  const char *e = std::getenv("TURBO_BUG");
  if (!e || !*e) return false;
  const size_t n = std::strlen(name);
  for (const char *p = e; *p;) {
    const char *end = std::strchr(p, ',');
    const size_t len = end ? static_cast<size_t>(end - p) : std::strlen(p);
    if ((len == n && std::strncmp(p, name, n) == 0) || (len == 3 && std::strncmp(p, "all", 3) == 0)) {
      return true;
    }
    if (!end) break;
    p = end + 1;
  }
  return false;
}

} // namespace turbo
