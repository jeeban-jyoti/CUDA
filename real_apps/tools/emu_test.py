#!/usr/bin/env python3
"""Checks every app on the CPU emulator (emu/dsm_emu.h), no GPU needed.

    python3 tools/emu_test.py               # all apps in tools/emu_tests.txt
    python3 tools/emu_test.py jacobi2d nbody

Each line of tools/emu_tests.txt is "<app> key=value ...".  Every line is run
three times, with the emulator's three scheduling orders (random, lowest block
rank first, highest block rank first), and must end with exit code 0 and
status=OK (both versions match the CPU reference and each other).  A line that
starts with "<app> !3" must end with exit code 3 (DSM_SKIPPED) instead.
Build: g++ -std=c++17 -O2 -x c++ -DDSM_EMU -I<real_apps> <app>.cu
"""
import os
import pathlib
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent


def main():
    only = set(sys.argv[1:])
    tests = []
    for line in (ROOT / "tools" / "emu_tests.txt").read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        app, args = parts[0], parts[1:]
        expect = 0
        if args and args[0].startswith("!"):
            expect = int(args[0][1:])
            args = args[1:]
        if only and app not in only:
            continue
        tests.append((app, args, expect))
    build = pathlib.Path(tempfile.mkdtemp(prefix="emu_build_"))
    built = {}
    fails = 0
    runs = 0
    for app, args, expect in tests:
        if app not in built:
            exe = build / app
            t = time.time()
            r = subprocess.run(["g++", "-std=c++17", "-O2", "-x", "c++", "-DDSM_EMU", f"-I{ROOT}",
                                str(ROOT / f"{app}.cu"), "-o", str(exe)], capture_output=True, text=True)
            if r.returncode != 0:
                print(f"BUILD {app}: compile error\n{r.stderr[:4000]}")
                fails += 1
                built[app] = None
                continue
            built[app] = exe
            print(f"built {app} ({time.time() - t:.1f} s)")
        exe = built[app]
        if exe is None:
            continue
        for order in (1, 2, 3):
            env = dict(os.environ, DSM_EMU_ORDER=str(order), DSM_EMU_SEED=str(order * 7 + 1))
            t = time.time()
            try:
                r = subprocess.run([str(exe)] + args, capture_output=True, text=True, env=env, timeout=600)
                out, rc = r.stdout + r.stderr, r.returncode
            except subprocess.TimeoutExpired:
                out, rc = "TIMEOUT", -1
            runs += 1
            res = [l for l in out.splitlines() if l.startswith("RESULT")]
            status = res[-1].split()[2] if res else "no RESULT line"
            ok = rc == expect and (expect != 0 or "status=OK" in status)
            if not ok:
                fails += 1
                print(f"FAIL {app} order={order} rc={rc} {status} :: {' '.join(args)}")
                for l in out.splitlines():
                    if "✗" in l or "EMU" in l or "INVALID" in l or "SKIPPED" in l or "error" in l.lower():
                        print("     " + l[:300])
            elif order == 1:
                sp = [w for w in (res[-1].split() if res else []) if w.startswith("speedup=")]
                print(f"ok   {app} ({time.time() - t:.1f} s) :: {' '.join(args)}")
    print(f"\n{runs - fails} of {runs} runs passed" + ("" if not fails else f", {fails} FAILED"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
