#pragma once
// Lightweight opt-in op profiler. Enable with the environment variable
// TURBO_PROFILE=1; scopes are then timed and aggregated by name, and
// turbo::prof::report() prints a table (turbo_chat does so at exit).
#include <chrono>
#include <ostream>

namespace turbo {
namespace prof {

bool enabled();
void add(const char *name, double ms);
void report(std::ostream &os);
void reset();

class Scope {
public:
  explicit Scope(const char *name) : name_(enabled() ? name : nullptr) {
    if (name_) t0_ = std::chrono::steady_clock::now();
  }
  ~Scope() {
    if (name_) add(name_, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_).count());
  }
  Scope(const Scope &) = delete;
  Scope &operator=(const Scope &) = delete;

private:
  const char *name_;
  std::chrono::steady_clock::time_point t0_;
};

} // namespace prof
} // namespace turbo
