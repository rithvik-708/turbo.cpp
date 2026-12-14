# Comparing turbo.cpp with llama.cpp

`compare.py` runs turbo.cpp's `turbo_bench` and llama.cpp's `llama-bench` on the same GGUF file and GPU,
with the same test definitions, and writes `results.json` and `report.md`.

## 1. Build both engines

turbo.cpp (this repo), CPU and CUDA builds:
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DTURBO_CUDA=ON \
      -DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_CUDA_HOST_COMPILER=g++-13 && cmake --build build-cuda -j
```

llama.cpp, with CUDA, next to this repo (where `compare.py` looks by default):
```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp ../bench-engines/llama.cpp
cmake -S ../bench-engines/llama.cpp -B ../bench-engines/llama.cpp/build -DCMAKE_BUILD_TYPE=Release \
      -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
      -DCMAKE_C_COMPILER=gcc-13 -DCMAKE_CXX_COMPILER=g++-13 -DCMAKE_CUDA_HOST_COMPILER=g++-13
cmake --build ../bench-engines/llama.cpp/build -j6 --target llama-bench
```
(or pass any `llama-bench` with `--llama-bench /path/to/llama-bench`).

## 2. Run

```bash
python3 benchmarks/compare/compare.py -m /path/to/Llama-3.2-3B-Instruct-Q4_K_M.gguf
```
Defaults: `pp512` and `tg128` at empty context and at a 4096-token context on the GPU, `pp512` and `tg128` on the CPU,
5 timed runs × 2 rounds, 20 s cool-downs; about 25 minutes with both engines. `--quick` checks the pipeline in a minute;
`--no-cpu` skips the CPU runs. Results go to `benchmarks/compare/results/<time>/` (git-ignored).

For laptop numbers worth publishing: plug in the charger, use the performance power profile, close other GPU apps,
and let the machine cool down first. The report records AC power, the power profile and GPU temperature/clocks per run.

## What is measured

| Test | Meaning |
|---|---|
| `ppN` | prompt processing: an N-token prompt into an empty KV cache (tokens/s) |
| `tgN` | text generation: N tokens decoded one at a time, no sampling (tokens/s) |
| `… @ dD` | the same with D tokens already in the KV cache (long-context cost) |

Both engines: all layers on the GPU, FP16 KV cache, one warm-up run, pseudo-random token ids. llama.cpp runs with flash
attention off and on and the report's headline uses its faster setting per test. CPU-only llama.cpp runs hide the GPU
(`CUDA_VISIBLE_DEVICES=`) so its CUDA build cannot offload prompt batches.

CPU runs try several thread counts (`--threads`, default `n/2-2,n/2,n`, e.g. `6,8,16`) and report each engine at
its fastest. On hybrid P/E-core CPUs the best count differs by engine: llama.cpp decode on an i7-13620H drops from
22 to 13 tokens/s going from 6 to 16 threads, while turbo.cpp is fastest at 16. A single fixed count would skew the
comparison.

`test_compare.py` (also run by `ctest` as `CompareScript`) tests the script with fake engines.
