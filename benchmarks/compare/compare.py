#!/usr/bin/env python3
"""Benchmark turbo.cpp against llama.cpp on the same model and hardware.

Runs turbo_bench (this repo) and llama-bench (llama.cpp) with identical test
definitions, pools the timed samples, and writes results.json + report.md:

    python3 benchmarks/compare/compare.py -m model.gguf \
        [--llama-bench /path/to/llama-bench] [--reps 5] [--rounds 2] [--quick]

Tests (same meaning in both tools):
    ppN       process an N-token prompt into an empty KV cache   -> tokens/s
    tgN       generate N tokens one at a time (no sampling)      -> tokens/s
    @ dD      the same, after D tokens are already in the cache (long context)

Fairness rules applied here:
  * same GGUF file, same GPU, all layers on the GPU, FP16 KV cache for both;
  * llama.cpp runs with flash attention off and on; the faster setting is the
    headline number for each test (llama.cpp at its best);
  * CPU-only runs hide the GPU from llama.cpp (CUDA_VISIBLE_DEVICES=""), since
    a CUDA build of llama.cpp otherwise offloads large prompt batches to it;
  * each tool does a warm-up run, then --reps timed runs; the engines alternate
    order over --rounds rounds with a cool-down between, and all samples are
    pooled, so one engine does not always run on a hotter GPU;
  * GPU clocks/temperature, AC power, driver and versions are recorded.

Only the Python standard library is used.
"""
import argparse
import datetime as dt
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

def sh(cmd, env=None, check=False):
    """Runs cmd (a list); returns (exit code, stdout, stderr)."""
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if check and p.returncode != 0:
        raise RuntimeError(f"{' '.join(map(str, cmd))} failed ({p.returncode}):\n{p.stderr[-2000:]}")
    return p.returncode, p.stdout, p.stderr


def gpu_state():
    """Current GPU temperature, SM clock and power draw (empty dict without nvidia-smi)."""
    if not shutil.which("nvidia-smi"):
        return {}
    rc, out, _ = sh(["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm,power.draw",
                     "--format=csv,noheader,nounits"])
    if rc != 0 or not out.strip():
        return {}
    t, clk, pw = [x.strip() for x in out.strip().splitlines()[0].split(",")]
    return {"temp_c": t, "sm_clock_mhz": clk, "power_w": pw}


def environment():
    env = {"date": dt.datetime.now().isoformat(timespec="seconds"),
           "os": f"{platform.system()} {platform.release()}", "python": platform.python_version()}
    rc, out, _ = sh(["lscpu"])
    if rc == 0:
        m = re.search(r"Model name:\s*(.+)", out)
        env["cpu"] = m.group(1).strip() if m else ""
    env["cpu_threads"] = os.cpu_count()
    try:
        kb = int(re.search(r"MemTotal:\s*(\d+)", Path("/proc/meminfo").read_text()).group(1))
        env["ram_gb"] = round(kb / 1024 / 1024, 1)
    except Exception:
        pass
    if shutil.which("nvidia-smi"):
        rc, out, _ = sh(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,power.limit",
                         "--format=csv,noheader"])
        if rc == 0 and out.strip():
            name, drv, mem, plim = [x.strip() for x in out.strip().splitlines()[0].split(",")]
            env.update(gpu=name, driver=drv, vram=mem, gpu_power_limit=plim)
    if shutil.which("nvcc"):
        rc, out, _ = sh(["nvcc", "--version"])
        m = re.search(r"release ([\d.]+)", out)
        env["cuda"] = m.group(1) if m else ""
    # Laptops: on battery the GPU and CPU are throttled hard.
    ac = [p for p in Path("/sys/class/power_supply").glob("A*") if (p / "online").exists()]
    if ac:
        env["on_ac_power"] = any((p / "online").read_text().strip() == "1" for p in ac)
    if shutil.which("powerprofilesctl"):
        rc, out, _ = sh(["powerprofilesctl", "get"])
        if rc == 0:
            env["power_profile"] = out.strip()
    rc, out, _ = sh(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"])
    if rc == 0:
        dirty = sh(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"])[1].strip()
        env["turbo_commit"] = out.strip() + ("-dirty" if dirty else "")
    return env


# ---------------------------------------------------------------------------
# Engines
# ---------------------------------------------------------------------------

def parse_jsonl(text):
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("{"):
            rows.append(json.loads(line))
    return rows


def test_name(row):
    """'pp512', 'tg128', 'pp512 @ d4096' from a llama-bench / turbo_bench row."""
    name = f"pp{row['n_prompt']}" if row.get("n_prompt") else f"tg{row['n_gen']}"
    if row.get("n_depth"):
        name += f" @ d{row['n_depth']}"
    return name


class Turbo:
    """turbo_bench from a CPU build and/or a CUDA build of this repo."""

    def __init__(self, cpu_bin, gpu_bin):
        self.cpu_bin = cpu_bin if cpu_bin and Path(cpu_bin).exists() else None
        self.gpu_bin = gpu_bin if gpu_bin and Path(gpu_bin).exists() else None

    def run(self, model, backend, pp, tg, depth, reps, threads):
        """threads: list of CPU thread counts (CPU runs take one invocation each)."""
        binary = self.gpu_bin if backend == "gpu" else (self.cpu_bin or self.gpu_bin)
        if not binary:
            return None, f"no turbo_bench binary for {backend}"
        base = [binary, "-m", model, "-p", ",".join(map(str, pp)), "-n", ",".join(map(str, tg)),
                "-d", ",".join(map(str, depth)), "-r", str(reps), "-o", "jsonl"]
        cmds = [base + ["--gpu"]] if backend == "gpu" else [base + ["-t", str(t)] for t in threads]
        rows = []
        for cmd in cmds:
            rc, out, err = sh(cmd)
            if rc != 0:
                return None, f"turbo_bench failed ({rc}): {err.strip()[-500:]}"
            part = parse_jsonl(out)
            for r in part:
                r["engine"] = "turbo.cpp"
                r["config"] = "turbo.cpp" if backend == "gpu" else \
                    f"turbo.cpp ({r.get('n_threads', cmd[-1])} threads)"
            rows += part
        return rows, " ; ".join(" ".join(c) for c in cmds)


class LlamaCpp:
    """llama-bench from llama.cpp; adapts to the flags this build supports."""

    def __init__(self, binary):
        self.bin = binary
        self.help = ""
        self.version = ""
        if binary:
            _, out, err = sh([binary, "--help"])
            self.help = out + err
            rc, out, err = sh([binary, "--version"])
            self.version = (out + err).strip().splitlines()[0] if (out + err).strip() else ""

    @property
    def available(self):
        return bool(self.bin)

    def supports_depth(self):
        return bool(re.search(r"(^|\s)(-d,|--n-depth)", self.help))

    def fa_values(self):
        """Flash-attention values for (off, on): newer builds take on/off/auto."""
        line = next((l for l in self.help.splitlines() if "-fa" in l or "flash-attn" in l), "")
        return ("off", "on") if "on" in line and "off" in line else ("0", "1")

    def run(self, model, backend, pp, tg, depth, reps, threads, flash_attn=None):
        cmd = [self.bin, "-m", model, "-p", ",".join(map(str, pp)), "-n", ",".join(map(str, tg)),
               "-r", str(reps), "-o", "jsonl"]
        if any(depth):
            if not self.supports_depth():
                return None, "this llama-bench has no -d (context depth) option"
            cmd += ["-d", ",".join(map(str, depth))]
        env = dict(os.environ)
        if backend == "gpu":
            cmd += ["-ngl", "99"]
            if flash_attn is not None:
                cmd += ["-fa", self.fa_values()[1 if flash_attn else 0]]
        else:
            cmd += ["-ngl", "0", "-t", ",".join(map(str, threads))]
            env["CUDA_VISIBLE_DEVICES"] = ""  # really CPU-only: no batch offload
        rc, out, err = sh(cmd, env=env)
        if rc != 0:
            return None, f"llama-bench failed ({rc}): {err.strip()[-500:]}"
        rows = parse_jsonl(out)
        for r in rows:
            r["engine"] = "llama.cpp"
            if backend == "gpu":
                r["config"] = "llama.cpp" if flash_attn is None else \
                    f"llama.cpp (FA {'on' if flash_attn else 'off'})"
            else:
                r["config"] = f"llama.cpp ({r.get('n_threads', threads[0])} threads)"
        return rows, " ".join(cmd)


def find_llama_bench(explicit):
    if explicit:
        return explicit if Path(explicit).exists() else None
    for c in [shutil.which("llama-bench"),
              REPO.parent / "bench-engines" / "llama.cpp" / "build" / "bin" / "llama-bench"]:
        if c and Path(c).exists():
            return str(c)
    return None


# ---------------------------------------------------------------------------
# Running and pooling
# ---------------------------------------------------------------------------

def pool(rows):
    """Merges the samples of identical (config, backend, test) rows from several rounds."""
    merged = {}
    for r in rows:
        key = (r["config"], r["backend_label"], test_name(r))
        m = merged.setdefault(key, {"config": r["config"], "engine": r.get("engine", ""),
                                    "backend": r["backend_label"], "test": test_name(r),
                                    "samples_ts": [], "meta": r})
        m["samples_ts"].extend(r["samples_ts"])
    out = []
    for m in merged.values():
        s = m["samples_ts"]
        m["avg_ts"] = statistics.fmean(s)
        m["stddev_ts"] = statistics.stdev(s) if len(s) > 1 else 0.0
        out.append(m)
    return out


def default_threads():
    """Thread counts to try on the CPU. Hybrid CPUs (P + E cores, SMT) often run
    decode fastest on the performance cores only, and engines differ in where
    their optimum lies, so each engine is measured at several counts and
    reported at its best: (n/2 - 2, n/2, n), e.g. 6, 8, 16 on 16 threads."""
    n = os.cpu_count() or 1
    return ",".join(map(str, sorted({t for t in (n // 2 - 2, n // 2, n) if t > 0})))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-m", "--model", required=True, help="GGUF model (the same file for both engines)")
    ap.add_argument("--llama-bench", help="path to llama.cpp's llama-bench (default: PATH, then "
                    "../bench-engines/llama.cpp/build/bin/llama-bench)")
    ap.add_argument("--turbo-gpu", default=str(REPO / "build-cuda" / "turbo_bench"))
    ap.add_argument("--turbo-cpu", default=str(REPO / "build" / "turbo_bench"))
    ap.add_argument("--reps", type=int, default=5, help="timed runs per test per round")
    ap.add_argument("--rounds", type=int, default=2, help="rounds; engine order alternates")
    ap.add_argument("--cooldown", type=float, default=20, help="seconds between runs")
    ap.add_argument("--threads", default=default_threads(),
                    help="comma-separated CPU thread counts to try in CPU runs; each engine is "
                         "reported at its fastest (default: %(default)s)")
    ap.add_argument("--depth", type=int, default=4096, help="long-context depth for GPU tests (0: skip)")
    ap.add_argument("--no-cpu", action="store_true", help="skip the CPU-only runs")
    ap.add_argument("--quick", action="store_true", help="tiny settings to check the pipeline")
    ap.add_argument("-o", "--out", help="output directory (default benchmarks/compare/results/<time>)")
    args = ap.parse_args()

    model = str(Path(args.model).resolve())
    threads = [int(t) for t in str(args.threads).split(",") if t.strip()]
    if args.quick:
        args.reps, args.rounds, args.cooldown, args.depth = 1, 1, 0, 256
    out_dir = Path(args.out) if args.out else (
        REPO / "benchmarks" / "compare" / "results" / dt.datetime.now().strftime("%Y%m%d-%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)

    turbo = Turbo(args.turbo_cpu, args.turbo_gpu)
    llama = LlamaCpp(find_llama_bench(args.llama_bench))
    env = environment()
    env["llama_bench"] = llama.bin or "not found"
    env["llama_bench_version"] = llama.version

    pp, tg = ([64], [16]) if args.quick else ([512], [128])
    gpu_depths = [0] + ([args.depth] if args.depth else [])

    # (engine label, backend, callable) jobs for one round
    jobs = []
    if turbo.gpu_bin:
        jobs.append(("turbo.cpp", "gpu", lambda: turbo.run(model, "gpu", pp, tg, gpu_depths, args.reps, threads)))
    if llama.available:
        for fa in (False, True):
            jobs.append((f"llama.cpp FA {'on' if fa else 'off'}", "gpu",
                         lambda fa=fa: llama.run(model, "gpu", pp, tg, gpu_depths, args.reps, threads, fa)))
    if not args.no_cpu:
        cpu_pp = [64] if args.quick else [512]
        if turbo.cpu_bin or turbo.gpu_bin:
            jobs.append(("turbo.cpp", "cpu", lambda: turbo.run(model, "cpu", cpu_pp, tg, [0], args.reps, threads)))
        if llama.available:
            jobs.append(("llama.cpp", "cpu", lambda: llama.run(model, "cpu", cpu_pp, tg, [0], args.reps, threads)))

    rows, log = [], []
    for rnd in range(args.rounds):
        order = jobs if rnd % 2 == 0 else list(reversed(jobs))
        for label, backend, fn in order:
            before = gpu_state()
            print(f"[round {rnd + 1}/{args.rounds}] {label} ({backend}) ... GPU {before}", flush=True)
            t0 = time.time()
            result, info = fn()
            entry = {"round": rnd + 1, "job": label, "backend": backend, "gpu_before": before,
                     "gpu_after": gpu_state(), "seconds": round(time.time() - t0, 1), "command_or_error": info}
            log.append(entry)
            if result is None:
                print(f"    skipped: {info}", flush=True)
            else:
                for r in result:
                    r["backend_label"] = "GPU" if backend == "gpu" else "CPU"
                rows.extend(result)
                for r in result:
                    print(f"    {test_name(r):>16}: {r['avg_ts']:9.2f} t/s", flush=True)
            if args.cooldown:
                time.sleep(args.cooldown)

    pooled = pool(rows)
    (out_dir / "results.json").write_text(json.dumps(
        {"environment": env, "settings": vars(args) | {"model": model}, "runs": log,
         "results": [{k: v for k, v in p.items() if k != "meta"} for p in pooled], "raw": rows},
        indent=2))
    report = render_report(env, args, model, pooled, log)
    (out_dir / "report.md").write_text(report)
    print(f"\nwrote {out_dir / 'report.md'} and {out_dir / 'results.json'}")
    if not llama.available:
        print("note: llama-bench not found, so only turbo.cpp was measured (pass --llama-bench).")


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def render_report(env, args, model, pooled, log):
    def fmt(p):
        return f"{p['avg_ts']:.2f} ± {p['stddev_ts']:.2f}" if p else "—"

    by = {(p["config"], p["backend"], p["test"]): p for p in pooled}
    tests_gpu = sorted({p["test"] for p in pooled if p["backend"] == "GPU"}, key=sort_key)
    tests_cpu = sorted({p["test"] for p in pooled if p["backend"] == "CPU"}, key=sort_key)
    llama_cfgs = sorted({p["config"] for p in pooled if p["engine"] == "llama.cpp" and p["backend"] == "GPU"})

    lines = ["# turbo.cpp vs llama.cpp — benchmark report", ""]
    lines += [f"Model: `{Path(model).name}`  ", f"Date: {env.get('date', '')}", ""]

    notes = Path(__file__).with_name("release_notes.md")
    if notes.exists():
        lines += [notes.read_text().strip(), ""]

    def best(engine, backend, test):
        cands = [by[k] for k in by if k[1] == backend and k[2] == test and by[k]["engine"] == engine]
        return max(cands, key=lambda p: p["avg_ts"]) if cands else None

    def best_llama(backend, test):
        return best("llama.cpp", backend, test)

    def setting(p):
        """' (FA on)' / ' (6 threads)' from a config label; '' if none."""
        return f" ({p['config'].split('(')[-1].rstrip(')')})" if p and "(" in p["config"] else ""

    lines += ["## Headline (GPU, all layers offloaded)", "",
              "| Test | turbo.cpp (t/s) | llama.cpp best (t/s) | turbo / llama.cpp |", "|---|---|---|---|"]
    for t in tests_gpu:
        a, b = by.get(("turbo.cpp", "GPU", t)), best_llama("GPU", t)
        ratio = f"{a['avg_ts'] / b['avg_ts']:.2f}×" if a and b else "—"
        lines.append(f"| {t} | {fmt(a)} | {fmt(b)}{setting(b)} | {ratio} |")
    lines.append("")

    if llama_cfgs:
        lines += ["## GPU detail", "", "| Test | turbo.cpp | " + " | ".join(llama_cfgs) + " |",
                  "|---|---|" + "---|" * len(llama_cfgs)]
        for t in tests_gpu:
            lines.append(f"| {t} | {fmt(by.get(('turbo.cpp', 'GPU', t)))} | "
                         + " | ".join(fmt(by.get((c, 'GPU', t))) for c in llama_cfgs) + " |")
        lines.append("")

    if tests_cpu:
        lines += ["## CPU only (each engine at its fastest thread count)", "",
                  "| Test | turbo.cpp best (t/s) | llama.cpp best (t/s) | turbo / llama.cpp |",
                  "|---|---|---|---|"]
        for t in tests_cpu:
            a, b = best("turbo.cpp", "CPU", t), best_llama("CPU", t)
            ratio = f"{a['avg_ts'] / b['avg_ts']:.2f}×" if a and b else "—"
            lines.append(f"| {t} | {fmt(a)}{setting(a)} | {fmt(b)}{setting(b)} | {ratio} |")
        lines.append("")
        cpu_cfgs = sorted({p["config"] for p in pooled if p["backend"] == "CPU"},
                          key=lambda c: (c.split(" ")[0], int(re.sub(r"\D", "", c) or 0)))
        lines += ["## CPU detail (every thread count)", "", "| Test | " + " | ".join(cpu_cfgs) + " |",
                  "|---|" + "---|" * len(cpu_cfgs)]
        for t in tests_cpu:
            lines.append(f"| {t} | " + " | ".join(fmt(by.get((c, 'CPU', t))) for c in cpu_cfgs) + " |")
        lines.append("")
        lines += ["## This update: turbo.cpp GPU vs turbo.cpp CPU", "", "| Test | CPU (t/s) | GPU (t/s) | Speed-up |",
                  "|---|---|---|---|"]
        for t in tests_cpu:
            c, g = best("turbo.cpp", "CPU", t), by.get(("turbo.cpp", "GPU", t))
            if c and g:
                lines.append(f"| {t} | {fmt(c)} | {fmt(g)} | {g['avg_ts'] / c['avg_ts']:.1f}× |")
        lines.append("")

    lines += ["## Method", "",
              "- **ppN**: process an N-token prompt into an empty KV cache; **tgN**: generate N tokens one at a time "
              "(no sampling); **@ dD**: after D tokens are already in the cache. Higher is better (tokens/second).",
              "- Both engines: same GGUF file, all layers on the GPU, FP16 KV cache, pseudo-random token ids, "
              "one warm-up run, then timed runs.",
              f"- {args.reps} timed runs per test per round × {args.rounds} rounds; engine order alternates each round "
              f"with {args.cooldown:g}s cool-downs; numbers are mean ± standard deviation of all pooled runs.",
              "- llama.cpp runs with flash attention off and on; the headline takes its faster setting per test.",
              "- CPU-only runs: llama.cpp with `-ngl 0` and the GPU hidden (`CUDA_VISIBLE_DEVICES=`), "
              f"turbo.cpp from its CPU build; each engine at thread counts {args.threads}, "
              "reported at its fastest per test (hybrid P/E-core CPUs make the best count differ by engine).",
              "- Tools: `turbo_bench` (this repo) and `llama-bench` (llama.cpp), which use the same test definitions.",
              ""]
    lines += ["## Environment", "", "| | |", "|---|---|"]
    for k in ["cpu", "cpu_threads", "ram_gb", "gpu", "vram", "gpu_power_limit", "driver", "cuda", "os",
              "on_ac_power", "power_profile", "turbo_commit", "llama_bench_version", "llama_bench"]:
        if k in env:
            lines.append(f"| {k} | {env[k]} |")
    lines += ["", "## Runs", "", "| Round | Job | Backend | GPU before (°C / MHz / W) | Seconds |", "|---|---|---|---|---|"]
    for e in log:
        g = e["gpu_before"]
        gs = f"{g.get('temp_c', '')} / {g.get('sm_clock_mhz', '')} / {g.get('power_w', '')}" if g else ""
        status = e["seconds"] if not str(e["command_or_error"]).startswith(("no ", "turbo_bench failed", "llama-bench failed", "this ")) else "skipped"
        lines.append(f"| {e['round']} | {e['job']} | {e['backend']} | {gs} | {status} |")
    lines.append("")
    return "\n".join(lines)


def sort_key(test):
    m = re.match(r"(pp|tg)(\d+)(?: @ d(\d+))?", test)
    return (int(m.group(3) or 0), m.group(1), int(m.group(2))) if m else (0, test, 0)


if __name__ == "__main__":
    sys.exit(main())
