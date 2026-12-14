// turbo_chat: command-line inference for LLaMA-family GGUF models.
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <omp.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#include <shellapi.h>
#else
#include <sys/resource.h>
#endif

#include "turbo/core/chat_template.hpp"
#include "turbo/core/generate.hpp"
#include "turbo/core/kv_cache.hpp"
#include "turbo/core/profiler.hpp"
#include "turbo/cuda/device.hpp"
#include "turbo/core/sampler.hpp"
#include "turbo/core/tokenizer.hpp"
#include "turbo/loader/gguf_loader.hpp"
#include "turbo/model/minigpt.hpp"

using namespace turbo;

namespace {

// ---------------------------------------------------------------------------
// Signals: first Ctrl+C stops the current generation, a second one (or one
// while idle at the prompt) exits.
// ---------------------------------------------------------------------------
std::atomic<bool> g_interrupt{false};
std::atomic<bool> g_generating{false};
std::atomic<int> g_sigint_count{0};

void on_sigint(int) {
  const int n = ++g_sigint_count;
  if (!g_generating.load() || n >= 2) {
    std::fputs("\n", stderr);
    std::_Exit(130);
  }
  g_interrupt.store(true);
#ifndef _WIN32
  std::signal(SIGINT, on_sigint);
#endif
}

#ifdef _WIN32
BOOL WINAPI console_handler(DWORD type) {
  if (type == CTRL_C_EVENT || type == CTRL_BREAK_EVENT) {
    on_sigint(SIGINT);
    return TRUE;
  }
  return FALSE;
}
#endif

#ifdef _WIN32
std::string wide_to_utf8(const wchar_t *w, int len = -1) {
  int n = WideCharToMultiByte(CP_UTF8, 0, w, len, nullptr, 0, nullptr, nullptr);
  std::string s(n > 0 ? n : 0, '\0');
  if (n > 0) WideCharToMultiByte(CP_UTF8, 0, w, len, s.data(), n, nullptr, nullptr);
  if (len == -1 && !s.empty() && s.back() == '\0') s.pop_back();
  return s;
}

// argv on Windows is in the ANSI code page; rebuild it as UTF-8.
std::vector<std::string> utf8_args(int argc, char **argv) {
  std::vector<std::string> out;
  int wargc = 0;
  LPWSTR *wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
  if (wargv) {
    for (int i = 0; i < wargc; ++i) out.push_back(wide_to_utf8(wargv[i]));
    LocalFree(wargv);
  } else {
    for (int i = 0; i < argc; ++i) out.emplace_back(argv[i]);
  }
  return out;
}
#else
std::vector<std::string> utf8_args(int argc, char **argv) { return std::vector<std::string>(argv, argv + argc); }
#endif

// Reads one line of UTF-8 text from stdin (console-aware on Windows).
bool read_line(std::string &line) {
#ifdef _WIN32
  HANDLE h = GetStdHandle(STD_INPUT_HANDLE);
  DWORD mode;
  if (h != INVALID_HANDLE_VALUE && GetConsoleMode(h, &mode)) {
    std::wstring w;
    wchar_t buf[512];
    DWORD got = 0;
    while (true) {
      if (!ReadConsoleW(h, buf, 512, &got, nullptr) || got == 0) return !w.empty();
      w.append(buf, got);
      if (!w.empty() && w.back() == L'\n') break;
    }
    while (!w.empty() && (w.back() == L'\n' || w.back() == L'\r')) w.pop_back();
    line = wide_to_utf8(w.c_str(), static_cast<int>(w.size()));
    return true;
  }
#endif
  return static_cast<bool>(std::getline(std::cin, line));
}

double peak_rss_mb() {
#ifdef _WIN32
  PROCESS_MEMORY_COUNTERS pmc;
  if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
    return pmc.PeakWorkingSetSize / (1024.0 * 1024.0);
  }
  return 0.0;
#else
  struct rusage ru;
  getrusage(RUSAGE_SELF, &ru);
#ifdef __APPLE__
  return ru.ru_maxrss / (1024.0 * 1024.0);
#else
  return ru.ru_maxrss / 1024.0;
#endif
#endif
}

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------
struct Options {
  std::string model;
  std::string prompt;
  std::string system = "You are a helpful assistant.";
  bool interactive = false;
  bool raw = false; // feed prompt verbatim (no chat template)
  int n_predict = 256;
  int ctx = 2048;
  int threads = 0;
  int batch = 512;
  bool verbose = false;
  bool gpu = false; // run the model on the CUDA GPU
  bool kv_f32 = false; // keep the GPU KV cache in FP32 instead of FP16
  int gpu_layers = -1;  // --gpu-layers N: offload only the last N blocks (-1: unset)
  SamplerParams sp;
};

void print_usage(const char *argv0) {
  std::cout
      << "Usage: " << argv0 << " -m <model.gguf> [options]\n\n"
      << "Options:\n"
      << "  -m, --model <path>        GGUF model file (required)\n"
      << "  -p, --prompt <text>       prompt (single-shot unless -i is given)\n"
      << "  -i, --interactive         multi-turn chat mode\n"
      << "  -s, --system <text>       system prompt (default: \"You are a helpful assistant.\")\n"
      << "      --raw                 do not apply a chat template to the prompt\n"
      << "  -n, --n-predict <int>     max tokens to generate per turn (default 256, -1 = until ctx full)\n"
      << "  -c, --ctx-size <int>      context size / KV-cache length (default 2048)\n"
      << "  -t, --threads <int>       OpenMP threads (default: all cores)\n"
      << "  -b, --batch-size <int>    prefill chunk size (default 512)\n"
      << "      --temp <float>        temperature, 0 = greedy (default 0.8)\n"
      << "      --top-k <int>         top-k sampling, 0 = off (default 40)\n"
      << "      --top-p <float>       nucleus sampling, 1 = off (default 0.95)\n"
      << "      --repeat-penalty <f>  repetition penalty, 1 = off (default 1.1)\n"
      << "      --repeat-last-n <int> window for the repetition penalty (default 64)\n"
      << "      --seed <uint64>       RNG seed (default: random)\n"
      << "      --gpu                 run on the NVIDIA GPU (needs a TURBO_CUDA=ON build)\n"
      << "  -ngl, --gpu-layers <int>  run only the last N layers (+ output head) on the GPU,\n"
      << "                            the rest on the CPU: for models larger than VRAM\n"
      << "      --kv-f32              GPU layers keep an FP32 KV cache (default FP16: half the memory)\n"
      << "      --verbose             print model/loader details\n"
      << "  -h, --help                show this help\n\n"
      << "Examples:\n"
      << "  " << argv0 << " -m Llama-3.2-1B-Instruct-Q8_0.gguf -p \"Why is the sky blue?\"\n"
      << "  " << argv0 << " -m tinyllama-1.1b-chat.Q4_0.gguf -i --temp 0.7\n";
}

bool parse_args(const std::vector<std::string> &argv, Options &o) {
  const int argc = static_cast<int>(argv.size());
  auto need = [&](int &i) -> std::string {
    if (i + 1 >= argc) throw std::invalid_argument("missing value for " + argv[i]);
    return argv[++i];
  };
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "-h" || a == "--help") { print_usage(argv[0].c_str()); std::exit(0); }
    else if (a == "-m" || a == "--model") o.model = need(i);
    else if (a == "-p" || a == "--prompt") o.prompt = need(i);
    else if (a == "-s" || a == "--system") o.system = need(i);
    else if (a == "-i" || a == "--interactive") o.interactive = true;
    else if (a == "--raw") o.raw = true;
    else if (a == "-n" || a == "--n-predict") o.n_predict = std::stoi(need(i));
    else if (a == "-c" || a == "--ctx-size") o.ctx = std::stoi(need(i));
    else if (a == "-t" || a == "--threads") o.threads = std::stoi(need(i));
    else if (a == "-b" || a == "--batch-size") o.batch = std::stoi(need(i));
    else if (a == "--temp") o.sp.temperature = std::stof(need(i));
    else if (a == "--top-k") o.sp.top_k = std::stoi(need(i));
    else if (a == "--top-p") o.sp.top_p = std::stof(need(i));
    else if (a == "--repeat-penalty") o.sp.repeat_penalty = std::stof(need(i));
    else if (a == "--repeat-last-n") o.sp.repeat_last_n = std::stoi(need(i));
    else if (a == "--seed") o.sp.seed = std::stoull(need(i));
    else if (a == "--verbose") o.verbose = true;
    else if (a == "--gpu") o.gpu = true;
    else if (a == "--kv-f32") o.kv_f32 = true;
    else if (a == "-ngl" || a == "--gpu-layers") o.gpu_layers = std::stoi(need(i));
    else if (o.model.empty() && !a.empty() && a[0] != '-') o.model = a; // legacy: positional model path
    else throw std::invalid_argument("unknown argument: " + a);
  }
  if (o.model.empty()) return false;
  if (o.ctx < 16) throw std::invalid_argument("--ctx-size must be >= 16");
  if (o.batch < 1) throw std::invalid_argument("--batch-size must be >= 1");
  if (!o.interactive && o.prompt.empty()) o.interactive = true; // nothing to do otherwise
  return true;
}

void print_stats(const GenerationResult &r) {
  std::cerr << std::fixed << std::setprecision(2) << "\n[perf] prefill: " << r.n_prompt << " tok in "
            << r.prefill_ms << " ms (" << (r.prefill_ms > 0 ? r.n_prompt * 1000.0 / r.prefill_ms : 0.0)
            << " tok/s) | decode: " << r.n_generated << " tok in " << r.decode_ms << " ms ("
            << (r.decode_ms > 0 ? r.n_generated * 1000.0 / r.decode_ms : 0.0) << " tok/s, "
            << (r.n_generated > 0 ? r.decode_ms / r.n_generated : 0.0) << " ms/tok)"
            << " | peak RSS: " << peak_rss_mb() << " MB\n";
}

} // namespace

int main(int argc, char **argv) {
#ifdef _WIN32
  SetConsoleOutputCP(CP_UTF8);
  SetConsoleCP(CP_UTF8);
  SetConsoleCtrlHandler(console_handler, TRUE);
  {
    // Opt out of EcoQoS / execution-speed throttling: on hybrid (P+E core)
    // CPUs Windows otherwise migrates the busy worker threads to E-cores and
    // down-clocks them, roughly halving decode speed.
    PROCESS_POWER_THROTTLING_STATE st{};
    st.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
    st.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
    st.StateMask = 0;
    SetProcessInformation(GetCurrentProcess(), ProcessPowerThrottling, &st, sizeof(st));
  }
#else
  std::signal(SIGINT, on_sigint);
#endif
  std::ios::sync_with_stdio(false);

  Options opt;
  try {
    if (!parse_args(utf8_args(argc, argv), opt)) {
      print_usage(argv[0]);
      return 1;
    }
  } catch (const std::exception &e) {
    std::cerr << "error: " << e.what() << "\n\n";
    print_usage(argv[0]);
    return 1;
  }
  if (opt.threads > 0) omp_set_num_threads(opt.threads);

  // TURBO_PROFILE=1 prints per-op timings when the program ends.
  struct ProfileReport {
    ~ProfileReport() {
      if (prof::enabled()) prof::report(std::cerr);
    }
  } profile_report;

  try {
    if (!std::filesystem::exists(std::filesystem::path(std::u8string(reinterpret_cast<const char8_t *>(opt.model.data()), opt.model.size())))) {
      throw std::runtime_error("model file not found: " + opt.model);
    }

    // ---- Load ----
    const auto t_load = std::chrono::steady_clock::now();
    GGUFLoader loader(opt.model, opt.verbose);
    loader.parse();
    const double mmap_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load).count();
    Tokenizer tokenizer(loader);
    MiniGPT model(loader, static_cast<size_t>(opt.ctx), opt.verbose);
    double vram_mb = 0.0;
    const bool use_gpu = opt.gpu || opt.gpu_layers > 0;
    if (use_gpu) {
      // Copy the weights to the GPU once: all of them (--gpu) or the last N
      // blocks and the output head (--gpu-layers N).
      size_t free_before = 0, free_after = 0, total = 0;
      cuda::memory_info(free_before, total);
      if (opt.gpu_layers >= 0) model.offload_layers(static_cast<size_t>(opt.gpu_layers));
      else model.to(Device::CUDA);
      cuda::memory_info(free_after, total);
      vram_mb = (free_before - free_after) / (1024.0 * 1024.0);
    }
    // Each layer's K/V live next to that layer's weights.
    KVCache cache = model.make_kv_cache(static_cast<size_t>(opt.ctx),
                                        use_gpu && !opt.kv_f32 ? DataType::FP16 : DataType::FP32);
    const double load_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load).count();

    const ChatTemplate tmpl = opt.raw ? ChatTemplate(ChatFormat::Raw)
                                      : ChatTemplate::detect(loader.get_chat_template(), tokenizer);
    const std::vector<int> stops = collect_stop_tokens(tokenizer, loader.eos_token_id(), loader.eot_token_id());
    Sampler sampler(opt.sp);

    std::cerr << "[turbo] model: " << (loader.model_name().empty() ? opt.model : loader.model_name()) << " ("
              << loader.architecture() << ", " << model.get_num_layers() << " layers, d=" << model.get_hidden_dim()
              << ", heads " << model.get_num_heads() << "/" << model.get_num_kv_heads() << ", vocab "
              << model.vocab_size() << ")\n"
              << "[turbo] template: " << tmpl.name() << " | ctx " << opt.ctx << " | threads "
              << omp_get_max_threads() << " | temp " << opt.sp.temperature << " top-k " << opt.sp.top_k
              << " top-p " << opt.sp.top_p << " repeat " << opt.sp.repeat_penalty << " seed "
              << sampler.seed() << "\n"
              << std::fixed << std::setprecision(1) << "[turbo] mmap+parse: " << mmap_ms
              << " ms | total load: " << load_ms << " ms | file: " << loader.file_size() / (1024.0 * 1024.0)
              << " MB\n";
    if (use_gpu) {
      std::cerr << "[turbo] device: " << cuda::get_device_info(0).name << " | layers on GPU: "
                << model.gpu_layers() << "/" << model.get_num_layers() << " | weights: " << vram_mb
                << " MB VRAM | KV cache: " << cache.size_bytes(Device::CUDA) / (1024.0 * 1024.0)
                << " MB GPU (" << (cache.dtype() == DataType::FP16 ? "FP16" : "FP32") << ") + "
                << cache.size_bytes(Device::CPU) / (1024.0 * 1024.0) << " MB CPU\n";
    }
    if (opt.verbose) loader.print_summary();

    auto on_text = [](const std::string &s) { std::cout << s << std::flush; };
    std::vector<int> history;
    std::vector<int> carry; // tokens to feed at the start of the next turn
    bool first_turn = true;
    const int n_predict = opt.n_predict < 0 ? opt.ctx : opt.n_predict;

    auto run_turn = [&](const std::string &user_text) -> bool {
      std::vector<int> tokens = carry;
      carry.clear();
      const std::string text = tmpl.user_turn(user_text, opt.system, first_turn);
      const bool add_bos = first_turn && loader.add_bos_token();
      std::vector<int> t = tokenizer.encode(text, add_bos);
      tokens.insert(tokens.end(), t.begin(), t.end());
      if (opt.verbose) std::cerr << "[turbo] prompt tokens: " << tokens.size() << "\n";

      g_interrupt.store(false);
      g_sigint_count.store(0);
      g_generating.store(true);
      GenerationResult r = generate(model, cache, tokenizer, sampler, tokens, n_predict, stops, on_text,
                                    history, &g_interrupt, static_cast<size_t>(opt.batch));
      g_generating.store(false);
      first_turn = false;
      std::cout << "\n" << std::flush;

      if (r.context_full) std::cerr << "[turbo] context full (" << opt.ctx << " tokens); use -c to enlarge.\n";
      if (r.interrupted) std::cerr << "[turbo] generation interrupted.\n";
      print_stats(r);

      if (r.pending_token >= 0) carry.push_back(r.pending_token);
      if (r.stop_token < 0 && tmpl.format() != ChatFormat::Raw) {
        std::vector<int> end = tokenizer.encode(tmpl.assistant_end(), false);
        carry.insert(carry.end(), end.begin(), end.end());
      }
      return !r.context_full;
    };

    if (!opt.prompt.empty()) {
      if (opt.interactive) std::cout << "> " << opt.prompt << "\n";
      if (!run_turn(opt.prompt)) return 0;
      if (!opt.interactive) return 0;
    }

    std::cerr << "[turbo] interactive mode: type a message, '/reset' to clear context, "
                 "'/exit' (or Ctrl+C at the prompt) to quit.\n";
    std::string line;
    while (true) {
      std::cout << "\n> " << std::flush;
      if (!read_line(line)) break;
      if (line == "/exit" || line == "/quit" || line == "exit" || line == "quit") break;
      if (line == "/reset") {
        cache.clear();
        history.clear();
        carry.clear();
        first_turn = true;
        std::cerr << "[turbo] context cleared.\n";
        continue;
      }
      if (line.empty()) continue;
      if (!run_turn(line)) {
        std::cerr << "[turbo] use /reset to start a new conversation.\n";
      }
    }
  } catch (const std::exception &e) {
    std::cerr << "\n[fatal] " << e.what() << "\n";
    return 1;
  }
  return 0;
}
