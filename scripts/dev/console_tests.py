"""console_tests.py <DemoConsole executable> <test class> [--part i/n] [--tests <start of a name>,...] [--skip <part of a name>,...] [--jobs N] [--limit seconds] [--out <file>]

Runs tests of SpawnDev.Codecs.DemoConsole, a process each, --jobs at a time. --part 2/16: the second of sixteen parts of the list (every sixteenth test,
so that the slow families are spread). DemoConsole exits 0 also when a test fails, so its TEST line decides. --out: a line for each test (result, seconds,
name, text). Exit code 1: a test failed or gave no result, or nothing ran.
"""
import argparse, concurrent.futures, json, pathlib, subprocess, sys, time

p = argparse.ArgumentParser()
p.add_argument("exe"); p.add_argument("cls"); p.add_argument("--part", default="1/1"); p.add_argument("--tests", default=""); p.add_argument("--skip", default="")
p.add_argument("--jobs", type=int, default=2); p.add_argument("--limit", type=int, default=1800); p.add_argument("--out", default="")
a = p.parse_args()
exe = pathlib.Path(a.exe).resolve()
exe = str(exe if exe.is_file() else exe.with_name(exe.name + ".exe"))
part, parts = map(int, a.part.split("/"))
split = lambda text: [x.strip() for x in text.split(",") if x.strip()]
want, unwanted = split(a.tests), split(a.skip)

listed = subprocess.run([exe], capture_output=True, text=True, timeout=300).stdout.splitlines()
names = sorted({l.strip().split(".", 1)[1] for l in listed if l.strip().startswith(a.cls + ".") and " " not in l.strip()})
todo = [n for n in names if not n.startswith("Bench_") and (not want or any(n.startswith(w) for w in want)) and not any(x in n for x in unwanted)]
everything, todo = len(todo), todo[part - 1::parts]
print(f"{len(names)} tests known, {everything} to run, {len(todo)} in part {a.part}", flush=True)
if everything and not todo: sys.exit(0)     # fewer tests than parts


def run(name):
    start = time.time()
    try:
        r = subprocess.run([exe, f"{a.cls}.{name}"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=a.limit)
    except subprocess.TimeoutExpired:
        return "FAILED", a.limit, name, f"no result after {a.limit} s"
    line = [l for l in r.stdout.splitlines() if l.startswith("TEST: ")]
    seconds = time.time() - start
    if not line: return "FAILED", seconds, name, f"no result, exit code {r.returncode}: {(r.stdout + r.stderr)[-1500:]}"
    d = json.loads(line[-1][6:])
    if d.get("Error"): return "FAILED", seconds, name, d["Error"]
    return ("ok" if d["ResultText"].startswith("Success") else "skipped"), seconds, name, d["ResultText"]


def told(name):     # said at once: a run that is cut off has said what it knew
    r = run(name)
    if r[0] == "FAILED": print(f"  FAILED {name}, {r[1]:.0f} s\n      {str(r[3])[:1500]}", flush=True)
    return r


with concurrent.futures.ThreadPoolExecutor(a.jobs) as pool: results = list(pool.map(told, todo))
if a.out:
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        for r in results: f.write(f"{r[0]}\t{r[1]:.1f}\t{r[2]}\t{' '.join(str(r[3]).split())[:2000]}\n")
count = {k: sum(r[0] == k for r in results) for k in ("FAILED", "ok", "skipped")}
print("slowest: " + ", ".join(f"{r[2]} {r[1]:.0f} s" for r in sorted(results, key=lambda r: -r[1])[:5]))
print(f"RESULTS: Failed: {count['FAILED']} Passed: {count['ok']} Skipped: {count['skipped']}")
sys.exit(1 if count["FAILED"] or not count["ok"] else 0)
