#include "turbo/core/profiler.hpp"
#include <algorithm>
#include <cstdlib>
#include <iomanip>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace turbo {
namespace prof {

namespace {
struct Entry {
  double ms = 0.0;
  long long calls = 0;
};
std::mutex &mu() {
  static std::mutex m;
  return m;
}
std::map<std::string, Entry> &table() {
  static std::map<std::string, Entry> t;
  return t;
}
} // namespace

bool enabled() {
  static const bool on = [] {
    const char *e = std::getenv("TURBO_PROFILE");
    return e != nullptr && e[0] != '\0' && e[0] != '0';
  }();
  return on;
}

void add(const char *name, double ms) {
  std::lock_guard<std::mutex> lock(mu());
  Entry &e = table()[name];
  e.ms += ms;
  ++e.calls;
}

void reset() {
  std::lock_guard<std::mutex> lock(mu());
  table().clear();
}

void report(std::ostream &os) {
  std::lock_guard<std::mutex> lock(mu());
  if (table().empty()) return;
  std::vector<std::pair<std::string, Entry>> rows(table().begin(), table().end());
  std::sort(rows.begin(), rows.end(), [](const auto &a, const auto &b) { return a.second.ms > b.second.ms; });
  os << "\n[profile] " << std::left << std::setw(22) << "op" << std::right << std::setw(12) << "total ms"
     << std::setw(10) << "calls" << std::setw(12) << "ms/call" << "\n";
  for (const auto &[name, e] : rows) {
    os << "[profile] " << std::left << std::setw(22) << name << std::right << std::fixed << std::setprecision(2)
       << std::setw(12) << e.ms << std::setw(10) << e.calls << std::setw(12) << e.ms / e.calls << "\n";
  }
}

} // namespace prof
} // namespace turbo
