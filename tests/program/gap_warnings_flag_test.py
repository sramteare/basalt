#!/usr/bin/env python3
"""--gap-warnings: a bad value is refused during argument parsing, with no GPU and no model.

usage: gap_warnings_flag_test.py <basalt engine binary>

--gap-warnings consumes the next word when it parses wholly as a number (whatever its value) or is
`all`; the value check then wants `all` or a finite number > 0, else it names --gap-warnings on
stderr and exits 2 (a stray positional is the old bug: `--gap-warnings 0` left `0` behind).
The good cases are `--gap-warnings 10 --help` and `--gap-warnings all --help`: the flags parse and
--help ends the run with 0 before any model or GPU is touched.
"""
import os
import subprocess
import sys

BAD = [
    ["--gap-warnings", "0"],
    ["--gap-warnings", "-5"],
    ["--gap-warnings=inf"],
    ["--gap-warnings=nan"],
    ["--gap-warnings=0"],
    ["--gap-warnings="],
    ["--gap-warnings=50abc"],
]
GOOD = [
    ["--gap-warnings", "10", "--help"],
    ["--gap-warnings", "all", "--help"],
]


def run(engine, words):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}   # behave as a box with no GPU: parsing must decide
    return subprocess.run([engine, *words], capture_output=True, text=True, timeout=30, env=env)


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    engine = sys.argv[1]
    fails = []
    for words in BAD:
        r = run(engine, words)
        if r.returncode != 2 or "--gap-warnings" not in r.stderr:
            fails.append(f"{' '.join(words)}: exit={r.returncode} stderr={r.stderr[:200]!r}")
    for words in GOOD:
        r = run(engine, words)
        if r.returncode != 0:
            fails.append(f"{' '.join(words)}: exit={r.returncode} stderr={r.stderr[:200]!r}")
    for f in fails:
        print("FAIL:", f)
    print("gap_warnings_flag_test: " + ("FAILED: %d" % len(fails) if fails else "all passed"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
