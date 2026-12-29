"""Run gpucheck on Modal GPUs, and learn reference values from the results.

modal run gpucheck/fleet.py --plan T4:2,L4:1             run and save to results/gpucheck/
modal run gpucheck/fleet.py --plan T4:1 --plant "sort"   run with a planted fault
modal run gpucheck/fleet.py --plan T4:1 --others         also run gpu-burn, nvbandwidth, gpu-fryer, ai-chip-integrity
python3 gpucheck/fleet.py                                rebuild fleet.json and golden.json (free, local)
"""
import collections, json, os, re, statistics as st, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results/gpucheck"
TYPES = ["T4", "L4", "A10", "L40S", "A100-40GB", "A100-80GB", "H100!", "H200"]


def learn():
    """Medians of speed per model, and majority answers per model and torch version."""
    rows = collections.defaultdict(dict)  # model -> uuid -> numbers; one vote per physical card
    f = HERE.parent / "results/modal.jsonl"
    for r in map(json.loads, f.read_text().splitlines() if f.exists() else []):
        rows[r["smi"]["/product_name"]][r["smi"]["/uuid"]] = (r["fp16"]["tflops"], r["fp16"]["mhz"], r["mem_gbps"], r["h2d_gbps"])
    votes = collections.defaultdict(dict)
    for p in OUT.glob("*.json"):
        r = json.loads(p.read_text())
        if r.get("plant"): continue
        s = r["speed"]; rows[r["model"]].setdefault(r["uuid"], (s["fp16_tflops_start"], s["start"]["mhz"], s["mem_gbps"], s["to_gpu_gbps"]))
        votes[f"{r['model']} | torch {r['torch']}"][r["uuid"]] = {k: a["digest"] for k, a in r["answers"].items() if a["kind"] == "peer"}
    fleet = {m: {"n": len(v), "fp16": st.median(x[0] for x in v.values()), "fp16_per_mhz": round(st.median(x[0] / x[1] for x in v.values()), 5),
                 "mem": st.median(x[2] for x in v.values()), "to_gpu": st.median(x[3] for x in v.values())} for m, v in sorted(rows.items())}
    golden, split = {}, []
    for key, cards in sorted(votes.items()):
        g = {}
        for k in sorted({k for c in cards.values() for k in c}):
            c = collections.Counter(d[k] for d in cards.values() if k in d); g[k] = c.most_common(1)[0][0]
            if len(c) > 1: split.append((key, k, dict(c)))
        golden[key] = {"cards": len(cards), "digests": g}
    (HERE / "fleet.json").write_text(json.dumps(fleet, indent=1)); (HERE / "golden.json").write_text(json.dumps(golden, indent=1))
    for m, v in fleet.items(): print(f"{m:45} {v['n']:3} cards  {v['fp16']:7} TFLOP/s  {v['mem']:6} GB/s")
    for k, v in golden.items(): print("answers:", k, v["cards"], "cards")
    print("disagreements:", split or "none")


if __name__ == "__main__": learn(); sys.exit()

import modal

image = (modal.Image.debian_slim(python_version="3.12").pip_install("torch==2.10.0", "numpy", "nvidia-ml-py")
         .add_local_file(HERE / "gpucheck.py", "/opt/gpucheck/gpucheck.py"))
for ref in ("fleet.json", "golden.json"):
    if (HERE / ref).exists(): image = image.add_local_file(HERE / ref, f"/opt/gpucheck/{ref}")
others = (
    modal.Image.from_registry("ghcr.io/huggingface/gpu-fryer:1.1.0", add_python="3.12").entrypoint([])
    .apt_install("git", "cmake", "build-essential", "libboost-program-options-dev")
    .run_commands("git clone -q --depth 1 https://github.com/wilicc/gpu-burn /opt/gpu-burn && cd /opt/gpu-burn && make",
                  "git clone -q --depth 1 https://github.com/NVIDIA/nvbandwidth /opt/nvbandwidth && cd /opt/nvbandwidth && cmake . && make -j8")
    .pip_install("torch==2.10.0", "numpy", "ai-chip-integrity")
)
app = modal.App("gpucheck")


def body(plant, soak, secs):
    sys.path.insert(0, "/opt/gpucheck")
    import gpucheck
    r = gpucheck.run(0, soak, secs, plant or None)
    r |= {"plant": plant, "cloud": os.environ.get("MODAL_CLOUD_PROVIDER"), "region": os.environ.get("MODAL_REGION"), "time": time.time()}
    return r


CMDS = {"gpu-burn": "cd /opt/gpu-burn && ./gpu_burn 20", "gpu-fryer": "gpu-fryer 20",
        "nvbandwidth": "/opt/nvbandwidth/nvbandwidth -d -t host_to_device_memcpy_ce device_to_host_memcpy_ce device_local_copy",
        "ai-chip-integrity": "cd /tmp && chip-integrity run --quick"}


def body_others():
    r = {"gpu": subprocess.run(["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()}
    for n, c in CMDS.items():
        t = time.time()
        try: p = subprocess.run(["bash", "-c", c], capture_output=True, text=True, errors="replace", timeout=150); rc, o = p.returncode, p.stdout + p.stderr
        except subprocess.TimeoutExpired as e: rc, o = "timeout", (e.stdout or b"").decode(errors="replace")
        r[n] = {"rc": rc, "secs": round(time.time() - t, 1), "out": o[-12000:]}
    return r


name = lambda t: re.sub(r"\W", "_", t)
kw = dict(cpu=4, memory=16384, timeout=420, single_use_containers=True)
F = {t: app.function(gpu=t, image=image, name="g_" + name(t), **kw)(body) for t in TYPES}
# Only build the third-party image when it is asked for: it takes minutes.
WITH_OTHERS = "--others" in sys.argv or not modal.is_local()
G = {t: app.function(gpu=t, image=others, name="o_" + name(t), **kw)(body_others) for t in TYPES} if WITH_OTHERS else {}


def finished(calls, end):
    """Yield results in the order they finish, so one queued GPU does not hide the others."""
    left = list(calls)
    while left and time.time() < end:
        for x in list(left):
            try: r = x[2].get(timeout=0)
            except (TimeoutError, modal.exception.TimeoutError): continue
            except Exception as e: r = e
            left.remove(x); yield x[0], x[1], r
        time.sleep(1)
    for t, kind, c in left: print(t, kind, "not finished in time, cancelled"); c.cancel()


@app.local_entrypoint()
def main(plan: str = "T4:1", plant: str = "", soak: float = 15, secs: float = 15, others: bool = False, wait: float = 150):
    import gpucheck
    OUT.mkdir(parents=True, exist_ok=True)
    want = [(t, int(k)) for t, k in (x.split(":") for x in plan.split(","))]
    calls = [(t, "check", F[t].spawn(plant, soak, secs)) for t, k in want for _ in range(k)]
    if others: calls += [(t, "others", G[t].spawn()) for t, _ in want]
    for t, kind, r in finished(calls, time.time() + wait):
        if isinstance(r, Exception): print(t, kind, "FAILED", type(r).__name__, str(r)[:600]); continue
        if kind == "others":
            (OUT.parent / f"others-{name(t).lower()}.json").write_text(json.dumps(r, indent=1))
            print("\nOTHERS", r["gpu"], {k: (v["rc"], v["secs"]) for k, v in r.items() if k != "gpu"}); continue
        (OUT / f"{name(t).lower()}-{r['uuid'][4:12]}{'-planted' if plant else ''}.json").write_text(json.dumps(r, indent=1))
        gpucheck.show(r); print("        ", r["cloud"], r["region"])
