#!/usr/bin/env python3
"""Tests for compare.py that need neither a GPU nor a real model or llama.cpp.

Fake turbo_bench and llama-bench executables print canned JSONL rows (in the
field layout both tools use); the tests check the parsing, the pooling across
rounds, the flash-attention choice, the CPU-only environment for llama.cpp and
the numbers in the report.

    python3 benchmarks/compare/test_compare.py
"""
import json
import os
import stat
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare  # noqa: E402

# A fake benchmark tool: prints one JSONL row per requested test, with a
# throughput taken from RATES[backend][test], and logs its argv + environment.
FAKE = textwrap.dedent("""\
    #!/usr/bin/env python3
    import json, os, sys
    args = sys.argv[1:]
    log = os.environ["FAKE_LOG"]
    with open(log, "a") as f:
        f.write(json.dumps({"tool": "%(tool)s", "argv": args,
                            "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES")}) + "\\n")
    if "--help" in args:
        print("  -d, --n-depth <n>\\n  -fa, --flash-attn <on|off|auto>")
        sys.exit(0)
    if "--version" in args:
        print("version: 9999 (fake)")
        sys.exit(0)
    def opt(name, default):
        return args[args.index(name) + 1] if name in args else default
    pp = [int(x) for x in opt("-p", "0").split(",") if x != "0"]
    tg = [int(x) for x in opt("-n", "0").split(",") if x != "0"]
    depth = [int(x) for x in opt("-d", "0").split(",")]
    gpu = ("--gpu" in args) or (opt("-ngl", "0") != "0")
    fa = opt("-fa", "off")
    threads = [int(x) for x in opt("-t", "16").split(",")]
    rates = %(rates)s
    reps = int(opt("-r", "1"))
    for t in threads:
        for d in depth:
            for kind, ns in (("pp", pp), ("tg", tg)):
                for n in ns:
                    base = rates["gpu" if gpu else "cpu"][kind] / (1 + d / 4096)
                    if "%(tool)s" == "llama" and gpu and fa == "on" and kind == "pp":
                        base *= 1.1  # flash attention helps llama.cpp prefill in this fake
                    if "%(tool)s" == "llama" and not gpu and kind == "tg" and t == 6:
                        base *= 1.25  # llama.cpp decodes faster on fewer threads in this fake
                    row = {"n_prompt": n if kind == "pp" else 0, "n_gen": n if kind == "tg" else 0,
                           "n_depth": d, "n_threads": t, "samples_ts": [base] * reps, "avg_ts": base,
                           "stddev_ts": 0.0}
                    print(json.dumps(row))
""")


def make_fake(dir_, tool, rates):
    p = Path(dir_) / f"fake_{tool}"
    p.write_text(FAKE % {"tool": tool, "rates": repr(rates)})
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return p


class CompareEndToEnd(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = self.tmp.name
        self.log = Path(d) / "calls.jsonl"
        self.turbo = make_fake(d, "turbo", {"gpu": {"pp": 2000.0, "tg": 80.0}, "cpu": {"pp": 60.0, "tg": 24.0}})
        self.llama = make_fake(d, "llama", {"gpu": {"pp": 2500.0, "tg": 90.0}, "cpu": {"pp": 70.0, "tg": 26.0}})
        self.model = Path(d) / "model.gguf"
        self.model.write_bytes(b"GGUF")
        self.out = Path(d) / "out"

    def tearDown(self):
        self.tmp.cleanup()

    def run_compare(self, *extra):
        env = dict(os.environ, FAKE_LOG=str(self.log))
        cmd = [sys.executable, str(HERE / "compare.py"), "-m", str(self.model), "--llama-bench", str(self.llama),
               "--turbo-gpu", str(self.turbo), "--turbo-cpu", str(self.turbo), "--reps", "2", "--rounds", "2",
               "--cooldown", "0", "--depth", "4096", "--threads", "6,16", "-o", str(self.out), *extra]
        p = subprocess.run(cmd, capture_output=True, text=True, env=env)
        self.assertEqual(p.returncode, 0, p.stderr)
        return json.loads((self.out / "results.json").read_text()), (self.out / "report.md").read_text()

    def calls(self, tool):
        return [json.loads(l) for l in self.log.read_text().splitlines() if json.loads(l)["tool"] == tool]

    def test_results_are_pooled_across_rounds(self):
        res, _ = self.run_compare()
        turbo_tg = next(r for r in res["results"]
                        if r["config"] == "turbo.cpp" and r["backend"] == "GPU" and r["test"] == "tg128")
        self.assertEqual(len(turbo_tg["samples_ts"]), 4)  # 2 reps x 2 rounds
        self.assertAlmostEqual(turbo_tg["avg_ts"], 80.0)

    def test_every_test_and_depth_is_present(self):
        res, _ = self.run_compare()
        names = {(r["config"], r["backend"], r["test"]) for r in res["results"]}
        for cfg in ("turbo.cpp", "llama.cpp (FA off)", "llama.cpp (FA on)"):
            for t in ("pp512", "tg128", "pp512 @ d4096", "tg128 @ d4096"):
                self.assertIn((cfg, "GPU", t), names)
        for cfg in ("turbo.cpp", "llama.cpp"):
            for t in (6, 16):
                self.assertIn((f"{cfg} ({t} threads)", "CPU", "pp512"), names)
                self.assertIn((f"{cfg} ({t} threads)", "CPU", "tg128"), names)

    def test_cpu_rows_use_each_engines_best_thread_count(self):
        _, report = self.run_compare()
        # llama.cpp tg128: 6 threads = 32.5 beats 16 threads = 26; turbo 24 -> 0.74x
        self.assertIn("| tg128 | 24.00 ± 0.00 (6 threads) | 32.50 ± 0.00 (6 threads) | 0.74× |", report)
        self.assertIn("## CPU detail (every thread count)", report)
        llama_cpu = [c["argv"] for c in self.calls("llama") if "-m" in c["argv"] and "-ngl" in c["argv"]
                     and c["argv"][c["argv"].index("-ngl") + 1] == "0"]
        self.assertTrue(llama_cpu and all(a[a.index("-t") + 1] == "6,16" for a in llama_cpu))
        turbo_t = [c["argv"][c["argv"].index("-t") + 1] for c in self.calls("turbo") if "-t" in c["argv"]]
        self.assertEqual(sorted(set(turbo_t)), ["16", "6"])

    def test_default_thread_counts(self):
        self.assertTrue(all(int(t) > 0 for t in compare.default_threads().split(",")))

    def test_headline_uses_llama_best_setting_and_ratio(self):
        _, report = self.run_compare()
        # pp512: llama FA on = 2750 beats FA off = 2500; turbo 2000 -> 0.73x
        self.assertRegex(report, r"\| pp512 \| 2000\.00 ± 0\.00 \| 2750\.00 ± 0\.00 \(FA on\) \| 0\.73× \|")
        # tg128: FA makes no difference in the fake; 80 / 90 = 0.89x
        self.assertRegex(report, r"\| tg128 \| 80\.00 ± 0\.00 \| 90\.00 ± 0\.00 \(FA (on|off)\) \| 0\.89× \|")

    def test_update_speedup_table(self):
        _, report = self.run_compare()
        self.assertIn("| pp512 | 60.00 ± 0.00 | 2000.00 ± 0.00 | 33.3× |", report)
        self.assertIn("| tg128 | 24.00 ± 0.00 | 80.00 ± 0.00 | 3.3× |", report)

    def test_llama_cpu_runs_hide_the_gpu_and_gpu_runs_offload(self):
        self.run_compare()
        runs = [c for c in self.calls("llama") if "-m" in c["argv"]]
        cpu = [c for c in runs if c["argv"][c["argv"].index("-ngl") + 1] == "0"]
        gpu = [c for c in runs if c["argv"][c["argv"].index("-ngl") + 1] == "99"]
        self.assertTrue(cpu and gpu)
        self.assertTrue(all(c["cuda_visible"] == "" for c in cpu))
        self.assertEqual({c["argv"][c["argv"].index("-fa") + 1] for c in gpu}, {"on", "off"})
        self.assertTrue(all("-d" in c["argv"] for c in gpu))

    def test_engine_order_alternates_between_rounds(self):
        self.run_compare("--no-cpu")
        order = [c["tool"] for c in json.loads("[" + ",".join(self.log.read_text().splitlines()) + "]")
                 if "-m" in c["argv"]]
        self.assertEqual(order, ["turbo", "llama", "llama", "llama", "llama", "turbo"])

    def test_without_llama_bench_turbo_still_runs(self):
        env = dict(os.environ, FAKE_LOG=str(self.log))
        cmd = [sys.executable, str(HERE / "compare.py"), "-m", str(self.model), "--llama-bench",
               str(Path(self.tmp.name) / "missing"), "--turbo-gpu", str(self.turbo), "--turbo-cpu",
               str(self.turbo), "--reps", "1", "--rounds", "1", "--cooldown", "0", "-o", str(self.out)]
        p = subprocess.run(cmd, capture_output=True, text=True, env=env)
        self.assertEqual(p.returncode, 0, p.stderr)
        report = (self.out / "report.md").read_text()
        self.assertIn("| tg128 | 80.00 ± 0.00 | — | — |", report)


class Helpers(unittest.TestCase):
    def test_test_names(self):
        self.assertEqual(compare.test_name({"n_prompt": 512, "n_gen": 0}), "pp512")
        self.assertEqual(compare.test_name({"n_prompt": 0, "n_gen": 128, "n_depth": 4096}), "tg128 @ d4096")

    def test_sort_puts_short_context_first(self):
        tests = ["tg128 @ d4096", "pp512", "tg128", "pp512 @ d4096"]
        self.assertEqual(sorted(tests, key=compare.sort_key), ["pp512", "tg128", "pp512 @ d4096", "tg128 @ d4096"])

    def test_old_llama_bench_uses_numeric_fa(self):
        l = compare.LlamaCpp(None)
        l.help = "  -fa, --flash-attn <0|1>   (default: 0)"
        self.assertEqual(l.fa_values(), ("0", "1"))
        l.help = "  -fa, --flash-attn <on|off|auto>"
        self.assertEqual(l.fa_values(), ("off", "on"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
