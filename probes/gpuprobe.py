"""Tiny Modal GPU probe: identity, history counters, ~2 s of load, location by RTT.
modal run probes/gpuprobe.py --plan T4:1
Each probe gets a fresh container (single_use_containers). Results append to results/modal.jsonl.
"""
import json, os, time
import modal

image = modal.Image.debian_slim(python_version="3.12").pip_install("torch", "numpy", "nvidia-ml-py")
app = modal.App("gpu-tester-probe", image=image)

AWS = """us-east-1 us-east-2 us-west-1 us-west-2 ca-central-1 sa-east-1 eu-west-1 eu-west-2 eu-west-3
eu-central-1 eu-north-1 eu-south-1 eu-south-2 ap-northeast-1 ap-northeast-2 ap-southeast-1 ap-southeast-2
ap-south-1 me-central-1 af-south-1""".split()


def rtts():
    import socket
    from concurrent.futures import ThreadPoolExecutor
    def one(r):
        try:
            ip = socket.gethostbyname(f"dynamodb.{r}.amazonaws.com")
            best = 1e9
            for _ in range(4):
                t = time.perf_counter()
                socket.create_connection((ip, 443), timeout=1).close()
                best = min(best, time.perf_counter() - t)
            return r, round(best * 1e3, 1)
        except OSError:
            return r, None
    with ThreadPoolExecutor(10) as p:
        return dict(p.map(one, AWS))


def body(sent):
    start = time.time()
    import subprocess, threading, urllib.request
    import xml.etree.ElementTree as ET
    out = {"cold_start_s": round(start - sent, 2), "ts": start,
           "cloud": os.environ.get("MODAL_CLOUD_PROVIDER"), "region": os.environ.get("MODAL_REGION")}
    xml = subprocess.run(["nvidia-smi", "-q", "-x"], capture_output=True, text=True).stdout
    g = ET.fromstring(xml).find("gpu")
    flat = {}
    def walk(e, p=""):
        for c in e:
            k = f"{p}/{c.tag}"
            if len(c): walk(c, k)
            elif (c.text or "").strip() not in ("", "N/A"): flat[k] = c.text.strip()
    walk(g)
    out["smi"] = {k: v for k, v in flat.items() if "supported_clocks" not in k and "processes" not in k}
    out["driver"] = ET.fromstring(xml).findtext("driver_version")
    cpu = open("/proc/cpuinfo").read()
    out["cpu"] = next((l.split(":")[1].strip() for l in cpu.splitlines() if "model name" in l), None)
    out["rtt_ms"] = rtts()
    try:
        out["colo"] = [l[5:] for l in urllib.request.urlopen("https://one.one.one.one/cdn-cgi/trace", timeout=2).read().decode().splitlines() if l.startswith("colo=")][0]
    except Exception as e:
        out["colo"] = None
    import pynvml as N
    N.nvmlInit(); h = N.nvmlDeviceGetHandleByIndex(0)
    def q(f, *a):
        try: return f(h, *a)
        except N.NVMLError as e: return None
    out["energy_kwh_since_driver_load"] = (lambda x: x and round(x / 3.6e9, 3))(q(N.nvmlDeviceGetTotalEnergyConsumption))
    out["pcie_replay"] = q(N.nvmlDeviceGetPcieReplayCounter)
    out["idle_w"] = q(N.nvmlDeviceGetPowerUsage)
    t = time.time(); import torch; d = torch.device("cuda")
    gen = torch.Generator().manual_seed(7); n = 8192
    a = torch.randn(n, n, generator=gen).to(d); b = torch.randn(n, n, generator=gen).to(d)
    out["torch_ready_s"] = round(time.time() - t, 2)
    samples, stop = [], threading.Event()
    def poll():
        while not stop.is_set():
            samples.append((time.perf_counter(), q(N.nvmlDeviceGetClockInfo, 1), q(N.nvmlDeviceGetPowerUsage),
                            q(N.nvmlDeviceGetTemperature, 0), q(N.nvmlDeviceGetCurrentClocksThrottleReasons)))
            time.sleep(0.02)
    th = threading.Thread(target=poll); th.start()
    def gemm(dtype, secs):
        x, y = a.to(dtype), b.to(dtype); r = x @ y; torch.cuda.synchronize()
        t0 = time.perf_counter(); k = 0; hashes = []; laps = []
        while time.perf_counter() - t0 < secs:
            t1 = time.perf_counter()
            for _ in range(4): torch.mm(x, y, out=r)
            torch.cuda.synchronize(); laps.append(time.perf_counter() - t1); k += 4
            hashes.append(r.view({2: torch.int16, 4: torch.int32}[r.element_size()]).sum(dtype=torch.int64))
        t2 = time.perf_counter()
        s = [z for z in samples if t0 + 0.2 < z[0] < t2]
        med = lambda i: (lambda v: v[len(v) // 2] if v else None)(sorted(z[i] for z in s if z[i] is not None))
        lap = sorted(laps)[len(laps) // 2]
        hs = {int(v) for v in hashes}
        return {"tflops": round(2 * n**3 * 4 / lap / 1e12, 2), "n": k, "hash": sorted(hs)[:3], "deterministic": len(hs) == 1,
                "mhz": med(1), "watts": (med(2) or 0) / 1e3, "temp": max((z[3] for z in s), default=None),
                "reasons": sorted({hex(z[4]) for z in s if z[4] is not None})}
    out["fp16"] = gemm(torch.float16, 1.5)
    out["fp32"] = gemm(torch.float32, 0.5)
    big = torch.zeros(2**28, device=d); dst = torch.empty_like(big); dst.copy_(big); torch.cuda.synchronize()
    v = []
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(8): dst.copy_(big)
        torch.cuda.synchronize(); v.append(8 * 2 * 2**30 / (time.perf_counter() - t0) / 1e9)
    out["mem_gbps"] = round(max(v))
    pin = torch.empty(2**28, dtype=torch.uint8, pin_memory=True); dv = torch.empty_like(pin, device=d); v = []
    for _ in range(4):
        t0 = time.perf_counter(); dv.copy_(pin); torch.cuda.synchronize(); v.append(2**28 / (time.perf_counter() - t0) / 1e9)
    out["h2d_gbps"] = round(max(v), 1)
    stop.set(); th.join()
    out["run_s"] = round(time.time() - start, 2)
    return out


TYPES = ["T4", "L4", "A10", "L40S", "A100-40GB", "A100-80GB", "H100", "H200", "RTX-PRO-6000", "B200", "B300", "any"]
F = {t: app.function(gpu=t, name="p_" + t.replace("-", "_"), single_use_containers=True, timeout=90, startup_timeout=300,
                     cpu=2, memory=8192, serialized=False)(body) for t in TYPES}


@app.local_entrypoint()
def main(plan: str = "T4:1"):
    calls = []
    for item in plan.split(","):
        t, k = item.split(":")
        calls += [(t, F[t].spawn(time.time())) for _ in range(int(k))]
    end = time.time() + 240
    with open(os.path.join(os.path.dirname(__file__), "../results/modal.jsonl"), "a") as f:
        for t, c in calls:
            try:
                r = c.get(timeout=max(1, end - time.time()))
            except Exception as e:
                print(t, "FAILED", type(e).__name__, str(e)[:150]); c.cancel(); continue
            r["request"] = t; f.write(json.dumps(r) + "\n"); f.flush()
            print(t, r["smi"]["/product_name"], r["cloud"], r["region"], r["colo"], "cold", r["cold_start_s"], "run", r["run_s"], r["fp16"]["tflops"], r["fp16"]["mhz"])
