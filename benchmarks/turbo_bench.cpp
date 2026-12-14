// turbo_bench: throughput benchmark with the same test definitions as
// llama.cpp's llama-bench, so the two engines can be compared number for number
// (benchmarks/compare/compare.py runs both).
//
//   turbo_bench -m model.gguf [-p 512] [-n 128] [-d 0,4096] [-r 5]
//               [--gpu | -ngl N] [--kv f16|f32] [-t threads] [-o table|jsonl]
//
// Tests (all lists are comma-separated; every combination is run):
//   ppN @ dD  prompt processing: D tokens are first put in the KV cache (not
//             timed), then an N-token prompt is processed (timed), in chunks of
//             at most 512 tokens like turbo_chat. Result: N / time.
//   tgN @ dD  text generation: after the same D-token fill, N tokens are
//             decoded one at a time (timed). Result: N / time.
// Every pass computes the last position's logits and copies them to the CPU,
// as llama.cpp's llama_decode + synchronize does; sampling is not included.
// Each test runs once as warm-up, then -r times on a fresh cache; reported as
// mean and standard deviation of tokens/second over the timed runs.
// Token ids are pseudo-random (fixed seed), as in llama-bench.
#include "turbo/core/kv_cache.hpp"
#include "turbo/cuda/device.hpp"
#include "turbo/loader/gguf_loader.hpp"
#include "turbo/model/minigpt.hpp"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace turbo;

namespace {

struct Options {
  std::string model;
  std::vector<size_t> pp = {512};
  std::vector<size_t> tg = {128};
  std::vector<size_t> depth = {0};
  int reps = 5;
  bool gpu = false;
  int gpu_layers = -1; // -1: unset
  bool kv_f32 = false;
  int threads = 0;
  bool jsonl = false;
};

std::vector<size_t> parse_list(const std::string &s) {
  std::vector<size_t> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ','))
    if (!item.empty()) out.push_back(std::stoul(item));
  return out;
}

void usage(const char *argv0) {
  std::cerr << "usage: " << argv0
            << " -m model.gguf [-p 512] [-n 128] [-d 0] [-r 5] [--gpu | -ngl N] [--kv f16|f32]"
               " [-t threads] [-o table|jsonl]\n"
               "  -p / -n / -d take comma-separated lists; 0 in -p or -n skips those tests.\n";
}

Options parse(int argc, char **argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto need = [&]() -> std::string {
      if (i + 1 >= argc) throw std::invalid_argument("missing value for " + a);
      return argv[++i];
    };
    if (a == "-m") o.model = need();
    else if (a == "-p") o.pp = parse_list(need());
    else if (a == "-n") o.tg = parse_list(need());
    else if (a == "-d") o.depth = parse_list(need());
    else if (a == "-r") o.reps = std::stoi(need());
    else if (a == "--gpu") o.gpu = true;
    else if (a == "-ngl") o.gpu_layers = std::stoi(need());
    else if (a == "--kv") o.kv_f32 = need() == "f32";
    else if (a == "-t") o.threads = std::stoi(need());
    else if (a == "-o") o.jsonl = need() == "jsonl";
    else if (a == "-h" || a == "--help") { usage(argv[0]); std::exit(0); }
    else throw std::invalid_argument("unknown argument " + a);
  }
  if (o.model.empty()) throw std::invalid_argument("-m is required");
  if (o.reps < 1) throw std::invalid_argument("-r must be >= 1");
  return o;
}

std::string json_escape(const std::string &s) {
  std::string out;
  for (char c : s) {
    if (c == '"' || c == '\\') out += '\\';
    out += c;
  }
  return out;
}

struct Result {
  std::string test; // "pp512" / "tg128"
  size_t n_prompt = 0, n_gen = 0, n_depth = 0;
  std::vector<double> samples_ts;
  double avg() const {
    double s = 0;
    for (double v : samples_ts) s += v;
    return s / samples_ts.size();
  }
  double stddev() const {
    if (samples_ts.size() < 2) return 0;
    const double m = avg();
    double s = 0;
    for (double v : samples_ts) s += (v - m) * (v - m);
    return std::sqrt(s / (samples_ts.size() - 1));
  }
};

class Bench {
public:
  Bench(MiniGPT &model, size_t ctx, DataType kv_type)
      : model_(model), ctx_(ctx), kv_type_(kv_type), rng_(42) {}

  // Seconds for one run of the test (fresh cache, untimed depth fill).
  double run_once(size_t n_prompt, size_t n_gen, size_t depth) {
    KVCache cache = model_.make_kv_cache(ctx_, kv_type_);
    feed(cache, random_ids(depth)); // context already in the cache: not timed
    const auto t0 = std::chrono::steady_clock::now();
    if (n_prompt > 0) {
      feed(cache, random_ids(n_prompt));
    } else {
      int tok = next_id();
      for (size_t i = 0; i < n_gen; ++i) {
        // forward() returns the logits copied to the CPU, so each step waits for
        // the GPU like llama-bench's decode + synchronize. The next token is
        // random (llama-bench does the same): sampling is not measured.
        model_.forward(std::vector<int>{tok}, &cache);
        cache.increment_seq_len(1);
        tok = next_id();
      }
    }
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }

private:
  // Processes ids in chunks of up to 512 (as turbo_chat's prefill does).
  void feed(KVCache &cache, const std::vector<int> &ids) {
    for (size_t i = 0; i < ids.size(); i += 512) {
      const size_t end = std::min(ids.size(), i + 512);
      model_.forward(std::vector<int>(ids.begin() + static_cast<long>(i), ids.begin() + static_cast<long>(end)),
                     &cache);
      cache.increment_seq_len(static_cast<int>(end - i));
    }
  }
  int next_id() { return static_cast<int>(rng_() % model_.vocab_size()); }
  std::vector<int> random_ids(size_t n) {
    std::vector<int> v(n);
    for (int &x : v) x = next_id();
    return v;
  }

  MiniGPT &model_;
  size_t ctx_;
  DataType kv_type_;
  std::mt19937 rng_;
};

} // namespace

int main(int argc, char **argv) {
  Options opt;
  try {
    opt = parse(argc, argv);
  } catch (const std::exception &e) {
    std::cerr << "turbo_bench: " << e.what() << "\n";
    usage(argv[0]);
    return 1;
  }
  if (opt.threads > 0) omp_set_num_threads(opt.threads);

  const bool use_gpu = opt.gpu || opt.gpu_layers > 0;
  if (use_gpu && cuda::device_count() == 0) {
    std::cerr << "turbo_bench: no CUDA device (or a CPU-only build)\n";
    return 1;
  }

  // Context large enough for the biggest depth + test.
  size_t ctx = 0;
  for (size_t d : opt.depth) {
    for (size_t p : opt.pp) ctx = std::max(ctx, d + p);
    for (size_t n : opt.tg) ctx = std::max(ctx, d + n);
  }
  ctx = std::max<size_t>(ctx, 16);

  GGUFLoader loader(opt.model);
  loader.parse();
  MiniGPT model(loader, ctx);
  if (use_gpu) {
    if (opt.gpu_layers >= 0) model.offload_layers(static_cast<size_t>(opt.gpu_layers));
    else model.to(Device::CUDA);
  }
  const DataType kv_type = use_gpu && !opt.kv_f32 ? DataType::FP16 : DataType::FP32;
  Bench bench(model, ctx, kv_type);

  std::vector<Result> tests;
  for (size_t d : opt.depth) {
    for (size_t p : opt.pp)
      if (p > 0) tests.push_back({"pp" + std::to_string(p), p, 0, d, {}});
    for (size_t n : opt.tg)
      if (n > 0) tests.push_back({"tg" + std::to_string(n), 0, n, d, {}});
  }

  const std::string gpu_name = use_gpu ? cuda::get_device_info(0).name : "";
  const std::string backend = !use_gpu ? "CPU" : (model.gpu_layers() == model.get_num_layers() ? "CUDA" : "CUDA+CPU");
  if (!opt.jsonl) {
    std::printf("| %-28s | %-8s | %4s | %3s | %-14s | %16s |\n", "model", "backend", "ngl", "kv", "test", "t/s");
    std::printf("|%s|%s|%s|%s|%s|%s|\n", std::string(30, '-').c_str(), std::string(10, '-').c_str(),
                std::string(6, '-').c_str(), std::string(5, '-').c_str(), std::string(16, '-').c_str(),
                std::string(18, '-').c_str());
  }
  for (Result &r : tests) {
    bench.run_once(r.n_prompt, r.n_gen, r.n_depth); // warm-up
    for (int i = 0; i < opt.reps; ++i) {
      const double sec = bench.run_once(r.n_prompt, r.n_gen, r.n_depth);
      r.samples_ts.push_back((r.n_prompt + r.n_gen) / sec);
    }
    const std::string label = r.test + (r.n_depth ? " @ d" + std::to_string(r.n_depth) : "");
    if (opt.jsonl) {
      std::ostringstream js;
      js << "{\"engine\": \"turbo.cpp\", \"model_filename\": \"" << json_escape(opt.model)
         << "\", \"model_type\": \"" << json_escape(loader.model_name()) << "\", \"backend\": \"" << backend
         << "\", \"gpu_info\": \"" << json_escape(gpu_name) << "\", \"n_gpu_layers\": " << model.gpu_layers()
         << ", \"n_threads\": " << omp_get_max_threads() << ", \"type_k\": \""
         << (kv_type == DataType::FP16 ? "f16" : "f32") << "\", \"n_prompt\": " << r.n_prompt
         << ", \"n_gen\": " << r.n_gen << ", \"n_depth\": " << r.n_depth << ", \"avg_ts\": " << r.avg()
         << ", \"stddev_ts\": " << r.stddev() << ", \"samples_ts\": [";
      for (size_t i = 0; i < r.samples_ts.size(); ++i) js << (i ? ", " : "") << r.samples_ts[i];
      js << "]}";
      std::printf("%s\n", js.str().c_str());
    } else {
      std::printf("| %-28.28s | %-8s | %4zu | %3s | %-14s | %9.2f ± %5.2f |\n", loader.model_name().c_str(),
                  backend.c_str(), model.gpu_layers(), kv_type == DataType::FP16 ? "f16" : "f32", label.c_str(),
                  r.avg(), r.stddev());
    }
    std::fflush(stdout);
  }
  return 0;
}
