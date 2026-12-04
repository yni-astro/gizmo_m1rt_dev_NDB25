#!/usr/bin/env python3
"""Run (or re-analyze) all M1RT_ORDER2 tests and print a summary table.

    python3 tests/m1rt/run_all.py [--np 4] [--only 01,02] [--force] [--rebuild] [--analyze-only]

Each test builds its own executable(s) under tests/m1rt/_work/build (set M1RT_SYSTYPE / M1RT_MPIRUN for your
machine), runs GIZMO under tests/m1rt/_work/<test>, and writes results/<test>.png and results/<test>.json.
"""
import argparse
import importlib.util
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = ["01_coupling", "02_linear_wave", "03_shadow", "04_radiative_shocks", "05_dynamic_diffusion",
         "06_m50_shock", "07_free_surface"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma-separated list of test prefixes, e.g. 01,02")
    ap.add_argument("--np", type=int, default=int(os.environ.get("M1RT_NP", "4")))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--build-only", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, HERE)
    import m1rt_testlib as T
    selected = [t for t in TESTS if not a.only or any(t.startswith(p.strip()) for p in a.only.split(","))]
    summary = []
    for t in selected:
        spec = importlib.util.spec_from_file_location(t, os.path.join(HERE, t, "run.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        args = T.common_args(["--np", str(a.np)] + (["--force"] if a.force else []) + (["--rebuild"] if a.rebuild else []) +
                             (["--analyze-only"] if a.analyze_only else []) + (["--build-only"] if a.build_only else []))
        t0 = time.time()
        try:
            ok = mod.main(args)
        except Exception as e:  # keep going with the other tests
            T.log("%s: ERROR %s" % (t, e))
            ok = False
        summary.append((t, ok, time.time() - t0))
    print("\n%-24s %-8s %s" % ("test", "result", "time [s]"))
    for t, ok, dt in summary:
        print("%-24s %-8s %.0f" % (t, ("BUILT" if a.build_only else "PASS") if ok else "FAIL", dt))
    if not a.build_only:
        write_summary(T.RESULTS_DIR)
    return all(ok for _, ok, _ in summary)


def write_summary(results_dir):
    """results/SUMMARY.md from the JSON files of all tests (whichever exist)"""
    lines = ["# M1RT_ORDER2 test results", "", "| test | result | date |", "|---|---|---|"]
    details = []
    for t in TESTS:
        fn = os.path.join(results_dir, t + ".json")
        if not os.path.exists(fn):
            lines.append("| %s | not run | |" % t)
            continue
        r = json.load(open(fn))
        lines.append("| %s | %s | %s |" % (t, "PASS" if r["passed"] else "FAIL", r.get("date", "")))
        details += ["", "## %s" % t, "", "![%s](%s.png)" % (t, t), "", "| check | value | threshold | |", "|---|---|---|---|"]
        for c in r["checks"]:
            details.append("| %s | %.4g | %s | %s |" % (c["name"].replace("|", "\\|"), c["value"], c["threshold"], "PASS" if c["passed"] else "FAIL"))
    with open(os.path.join(results_dir, "SUMMARY.md"), "w") as f:
        f.write("\n".join(lines + details) + "\n")


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
