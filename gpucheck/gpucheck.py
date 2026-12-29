"""gpucheck: three questions about a rented NVIDIA GPU, in about a minute.

  history  What has this card been through?      (nvidia-smi counters)
  speed    Is it as fast as others of its model? (compared with fleet.json)
  answers  Does it compute the right answers?    (many chip units, not only matrix multiply)

python gpucheck.py                 all three on GPU 0
python gpucheck.py --json out.json also save the raw numbers
python gpucheck.py --plant CASE    flip one bit in one run of CASE, to prove the check works
Needs: nvidia-smi, torch, numpy, nvidia-ml-py. Sends nothing anywhere.
"""
import argparse, json, re, subprocess, threading, time
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
OK, ASK, REJECT = "ok", "ask", "reject"
num = lambda s: float(m[0]) if s and (m := re.match(r"-?[\d.]+", s)) else None


# ---------------------------------------------------------------- history
def read_smi(gpu):
    xml = subprocess.run(["nvidia-smi", "-q", "-x", "-i", str(gpu)], capture_output=True, text=True, check=True).stdout
    flat = {}
    def walk(e, p=""):
        for c in e:
            if len(c): walk(c, f"{p}/{c.tag}")
            elif (c.text or "").strip() not in ("", "N/A"): flat[f"{p}/{c.tag}"] = c.text.strip()
    root = ET.fromstring(xml)
    walk(root.find("gpu"))
    flat = {k: v for k, v in flat.items() if "supported_clocks" not in k and "processes" not in k}
    flat["/driver_version"] = root.findtext("driver_version")
    return flat


def history(smi):
    """Facts and findings from the counters. Takes a dict, so saved readings can be checked too."""
    find, facts = [], {}
    end = lambda tail: next((v for k, v in smi.items() if k.endswith(tail)), None)
    n = lambda tail: num(end(tail)) or 0
    # Newer cards split cache errors into _parity and _secded, so add up every name that starts the same way.
    ecc = lambda kind: sum(num(v) or 0 for k, v in smi.items() if f"/ecc_errors/{kind}" in k)
    flag = lambda tail: (end(tail) or "No") not in ("No", "0")
    run, up = num(smi.get("/inforom_time_data/time_run")), num(smi.get("/gpu_uptime"))
    if run: facts["driver-loaded time, lifetime"] = f"{run / 86400:.0f} days"
    ser = smi.get("/serial", "")
    if re.fullmatch(r"\d{13}", ser) and 1 <= int(ser[3:5]) <= 53:
        facts["probable build date"] = f"week {int(ser[3:5])} of 20{ser[5:7]} (guess from the serial number)"
    if not any("ecc_errors/aggregate" in k for k in smi):
        find.append((ASK, "Error history is hidden", "No lifetime memory error counts are visible. Ask the provider for them."))
    unc = ecc("aggregate/dram_uncorrectable") + ecc("aggregate/sram_uncorrectable")
    cor = ecc("aggregate/dram_correctable") + ecc("aggregate/sram_correctable")
    facts["lifetime memory errors"] = f"{cor:.0f} corrected, {unc:.0f} uncorrectable"
    if ecc("volatile/dram_uncorrectable") + ecc("volatile/sram_uncorrectable"):
        find.append((REJECT, "Uncorrectable memory errors since the last reset", "Jobs on this card can crash now."))
    elif unc:
        find.append((ASK, f"{unc:.0f} uncorrectable memory error(s) in the past", "Usually repaired by a spare row, so it may run fine. But SF Compute's acceptance spec allows zero, which affects resale."))
    if flag("remapped_row_failure") or flag("unrepairable_memory"):
        find.append((REJECT, "Row remapping has failed", "This is NVIDIA's own trigger for a warranty return."))
    if any(map(flag, ("remapped_row_pending", "channel_repair_pending", "tpc_repair_pending", "pending_retirement"))):
        find.append((ASK, "A memory repair is waiting for a reset", "Ask for a reset, then test again."))
    if flag("sram_threshold_exceeded"):
        find.append((REJECT, "Cache error threshold exceeded", "This is NVIDIA's own trigger for a warranty return."))
    rows = n("remapped_row_unc") + n("remapped_row_corr")
    if rows: facts["memory rows replaced"] = f"{rows:.0f} of 512 allowed"
    if (smi.get("/gpu_recovery_action") or "None") != "None":
        find.append((REJECT, f"Driver asks for: {smi['/gpu_recovery_action']}", "The driver says this GPU needs recovery."))
    # These two counters restart when the driver loads, so compare them with uptime.
    if up and up > 600:
        for tail, what in (("sw_therm_slowdown", "heat"), ("hw_therm_slowdown", "heat (hardware protection)"), ("hw_power_brake", "the server's power brake")):
            share = n("counters_" + tail) / 1e6 / up
            if share > .01:
                find.append((ASK, f"Slowed by {what} for {share:.0%} of its uptime", "A short test can miss this. Points to cooling or power in the server."))
    if smi.get("/pci/replay_counter", "0") != "0": facts["PCIe replays"] = smi["/pci/replay_counter"]
    return facts, find


# ---------------------------------------------------------------- speed
class Sampler:
    """Reads clock, watts, temperature and slowdown reasons every 50 ms."""
    def __init__(self, gpu):
        import pynvml as N
        N.nvmlInit(); self.N, self.h, self.rows, self.stop = N, N.nvmlDeviceGetHandleByIndex(gpu), [], threading.Event()
        self.t = threading.Thread(target=self.loop, daemon=True); self.t.start()
    def q(self, f, *a):
        try: return f(self.h, *a)
        except self.N.NVMLError: return None
    def loop(self):
        N = self.N
        while not self.stop.wait(.05):
            self.rows.append((time.perf_counter(), self.q(N.nvmlDeviceGetClockInfo, 1), self.q(N.nvmlDeviceGetPowerUsage),
                              self.q(N.nvmlDeviceGetTemperature, 0), self.q(N.nvmlDeviceGetCurrentClocksThrottleReasons),
                              self.q(N.nvmlDeviceGetCurrPcieLinkGeneration), self.q(N.nvmlDeviceGetCurrPcieLinkWidth)))
    def between(self, a, b):
        s = [r for r in self.rows if a <= r[0] <= b]
        mid = lambda i: (lambda v: v[len(v) // 2] if v else None)(sorted(r[i] for r in s if r[i] is not None))
        bits = 0
        for r in s: bits |= r[4] or 0
        return {"mhz": mid(1), "watts": round((mid(2) or 0) / 1e3), "temp": max((r[3] for r in s if r[3] is not None), default=None),
                "reasons": bits, "gen": mid(5), "width": mid(6)}


BAD_REASONS = {0x8: "hardware slowdown", 0x20: "heat (software limit)", 0x40: "heat (hardware protection)", 0x80: "server power brake"}
LANE_GBPS = {3: .77, 4: 1.6, 5: 3.4}  # usable per lane, from healthy cards in results/modal.jsonl; newer links are not judged yet


def measure_speed(torch, dev, sampler, soak):
    out, n = {}, 8192
    g = torch.Generator().manual_seed(7)
    a, b = (torch.randn(n, n, generator=g).to(dev).to(torch.float16) for _ in range(2))
    r = a @ b; torch.cuda.synchronize()
    laps, t0 = [], time.perf_counter()
    while time.perf_counter() - t0 < soak:
        t = time.perf_counter()
        for _ in range(4): torch.mm(a, b, out=r)
        torch.cuda.synchronize(); laps.append((t - t0, time.perf_counter() - t))
    rate = lambda lo, hi: (lambda v: round(8 * n**3 / v[len(v) // 2] / 1e12, 1) if v else None)(sorted(d for s, d in laps if lo <= s < hi))
    out["fp16_tflops_start"], out["fp16_tflops_end"] = rate(.3, 2.3), rate(soak - 3, soak)
    out["start"], out["end"] = sampler.between(t0 + .3, t0 + 2.3), sampler.between(t0 + soak - 3, t0 + soak)
    del a, b, r
    big = torch.zeros(2**28, device=dev); dst = torch.empty_like(big); v = []
    for _ in range(6):
        t = time.perf_counter()
        for _ in range(8): dst.copy_(big)
        torch.cuda.synchronize(); v.append(8 * 2**31 / (time.perf_counter() - t) / 1e9)
    out["mem_gbps"] = round(max(v)); del big, dst
    pin, on = torch.empty(2**28, dtype=torch.uint8, pin_memory=True), torch.empty(2**28, dtype=torch.uint8, device=dev)
    t0 = time.perf_counter()
    for name, x, y in (("to_gpu_gbps", on, pin), ("from_gpu_gbps", pin, on)):
        v = []
        for _ in range(8):
            t = time.perf_counter(); x.copy_(y); torch.cuda.synchronize(); v.append(2**28 / (time.perf_counter() - t) / 1e9)
        out[name] = round(max(v), 1)
    link = sampler.between(t0, time.perf_counter()); out["link_gen"], out["link_width"] = link["gen"], link["width"]
    p2 = torch.empty_like(pin); v = []
    for _ in range(4):
        t = time.perf_counter(); p2.copy_(pin); v.append(2**28 / (time.perf_counter() - t) / 1e9)
    out["host_memcpy_gbps"] = round(max(v), 1)
    return out


def judge_speed(s, smi, fleet):
    find, ref = [], fleet.get(smi.get("/product_name"))
    if not ref or ref["n"] < 3:
        find.append((ASK, "Too few cards of this model to compare with", f"fleet.json has {ref['n'] if ref else 0}. Speed is measured but not judged."))
    else:
        gap = 1 - s["fp16_tflops_start"] / ref["fp16"]
        per = 1 - s["fp16_tflops_start"] / s["start"]["mhz"] / ref["fp16_per_mhz"]
        if per > .06:
            find.append((ASK, f"{per:.0%} slow for its clock speed", "Not explained by heat or power. Could be sharing, software or a faulty unit."))
        elif gap > .10:
            find.append((ASK, f"{gap:.0%} slower than typical, because its clock is low", f"{s['start']['mhz']} MHz at {s['start']['temp']} C. Look at cooling and power limit."))
        m = 1 - s["mem_gbps"] / ref["mem"]
        if m > .05: find.append((ASK, f"GPU memory is {m:.0%} slower than typical", "Published data shows some H200s run at 3 TB/s instead of 4."))
    if s["fp16_tflops_end"] and s["fp16_tflops_end"] < .93 * s["fp16_tflops_start"]:
        find.append((ASK, f"Slows down under load: {s['fp16_tflops_start']} to {s['fp16_tflops_end']} TFLOP/s", f"{s['start']['temp']} to {s['end']['temp']} C."))
    for bit, why in BAD_REASONS.items():
        if (s["start"]["reasons"] | s["end"]["reasons"]) & bit: find.append((ASK, f"Slowed during the test by {why}", "Reported by the driver."))
    d, h = s["from_gpu_gbps"], s["to_gpu_gbps"]
    top = num(smi.get("/pci/pci_gpu_link_info/link_widths/max_link_width"))
    if top and s["link_width"] and s["link_width"] < top:
        find.append((ASK, f"PCIe link is x{s['link_width']}, the card supports x{top:.0f}", "Common by design on some clouds. Matters if you move a lot of data."))
    want = LANE_GBPS.get(s["link_gen"], 0) * (s["link_width"] or 0)
    if want and min(d, h) < .7 * want:
        find.append((ASK, f"Host copies are slow: {h} GB/s in, {d} GB/s out, about {want:.0f} expected",
                     f"The link reports Gen{s['link_gen']} x{s['link_width']}, so the cause is elsewhere in the server or VM."))
    return find


# ---------------------------------------------------------------- answers
# "cpu" cases have one right answer by definition (integers, sorting, IEEE basic maths), so the CPU is the judge.
# "peer" cases depend on GPU model and library version, so other cards of the same model are the judge (golden.json).
def make_cases(torch, dev):
    import numpy as np
    F = torch.nn.functional
    ints = lambda seed, n, lo=-2**23, hi=2**23: torch.from_numpy(np.random.default_rng(seed).integers(lo, hi, n, dtype=np.int64))
    real = lambda seed, n, scale: ints(seed, n).double() * 2.0**-23 * scale      # exact, so equal on every machine
    N, cases = 2**22, {}
    def cpu(name, fn, *xs, ref=None):
        ref = (fn(*xs) if ref is None else ref).contiguous(); cases[name] = ("cpu", fn, [x.to(dev) for x in xs], ref.to(dev))
    i, j, d = ints(1, N), ints(2, N), ints(3, N, 1, 50000)
    cpu("int64 mul-add-xor", lambda a, b: (a * b + a) ^ b, i, j)
    cpu("int32 remainder", lambda a, b: a % b, i.int(), d.int())
    cpu("int64 cumsum", lambda a: a.cumsum(0), i)
    cpu("sort", lambda a: a.sort().values, i.int())
    cpu("bincount", lambda a: torch.bincount(a, minlength=50000), d)
    cpu("scatter", lambda p, a: torch.zeros_like(a).scatter_(0, p, a), torch.from_numpy(np.random.default_rng(4).permutation(N)), i)
    for t in (torch.float32, torch.float64):
        s = str(t)[6:]
        for k in (.01, 1, 10):
            x, y = real(5, N, k).to(t), real(6, N, k).to(t)
            y = torch.where(y == 0, torch.ones_like(y), y)
            cpu(f"{s} mul-add x{k}", lambda a, b: a * b + a, x, y)
            cpu(f"{s} divide x{k}", lambda a, b: a / b, x, y)
            cpu(f"{s} sqrt x{k}", lambda a: a.abs().sqrt(), x, ref=torch.from_numpy(np.sqrt(x.abs().numpy())))  # torch's CPU sqrt is not exactly rounded
    def peer(name, fn, *xs): cases[name] = ("peer", fn, [x.to(dev) for x in xs], None)
    def tf32(a, b):
        torch.backends.cuda.matmul.allow_tf32 = True
        try: return a @ b
        finally: torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    for k in (.1, 1, 10):
        m = lambda seed, n: real(seed, n * n, k).view(n, n)
        for t, n in ((torch.float16, 4096), (torch.bfloat16, 4096), (torch.float32, 4096), (torch.float64, 1024)):
            peer(f"matmul {str(t)[6:]} x{k}", lambda a, b: a @ b, (m(7, n) / 64).to(t), m(8, n).to(t))
        peer(f"matmul tf32 x{k}", tf32, m(7, 4096).float(), m(8, 4096).float())
        x = real(9, N, k).float().view(-1, 1024)
        for f in ("exp", "sin", "tanh"): peer(f"{f} x{k}", getattr(torch, f), x)
        peer(f"log x{k}", lambda a: (a.abs() + 1e-6).log(), x)
        peer(f"gelu x{k}", F.gelu, x)
        peer(f"softmax fp16 x{k}", lambda a: a.softmax(-1), x.half())
        peer(f"rmsnorm x{k}", lambda a: a * (a.pow(2).mean(-1, keepdim=True) + 1e-6).rsqrt(), x)
        q = real(10, 8 * 1024 * 512, k).to(torch.bfloat16).view(1, 8, 1024, 512)
        peer(f"attention bf16 x{k}", lambda a: F.scaled_dot_product_attention(a, a.flip(-1), a, is_causal=True), q)
    return cases


def as_ints(torch, x):
    x = x.contiguous()
    return x if not x.is_floating_point() else x.view({2: torch.int16, 4: torch.int32, 8: torch.int64}[x.element_size()])


def check_answers(torch, dev, seconds, plant=None):
    cases, res, t0, rounds = make_cases(torch, dev), {}, time.perf_counter(), 0
    weights = {}
    def digest(x):  # depends on position as well as value
        n = x.numel()
        if n not in weights: weights[n] = torch.arange(n, device=dev) * 2654435761 | 1
        return (x.view(-1).long() * weights[n]).sum()
    if plant and plant != "memory" and plant not in cases: raise SystemExit("unknown case; choose from: " + ", ".join(cases))
    marks = {k: [] for k in cases}
    while rounds < 3 or time.perf_counter() - t0 < seconds:
        for name, (kind, fn, xs, ref) in cases.items():
            o = as_ints(torch, fn(*xs))
            if name == plant and rounds == 1:
                o = o.clone(); o.view(-1)[o.numel() // 3] ^= 1
            marks[name].append((o != as_ints(torch, ref)).sum() if kind == "cpu" else digest(o))
        if dev != "cpu": torch.cuda.synchronize()
        rounds += 1
    for name, v in marks.items():
        v = torch.stack(v).tolist()
        if cases[name][0] == "cpu": res[name] = {"kind": "cpu", "runs": len(v), "wrong_runs": sum(x != 0 for x in v), "wrong_values": max(v)}
        else:
            top = max(set(v), key=v.count)
            res[name] = {"kind": "peer", "runs": len(v), "wrong_runs": len(v) - v.count(top), "digest": top}
    return res


def check_memory(torch, dev, limit=None, plant=None):
    """Write a pattern that depends on the address to 90% of free memory, read it back, then the inverse."""
    torch.cuda.empty_cache() if dev != "cpu" else None
    free = limit or int(torch.cuda.mem_get_info(dev)[0] * .9)
    n = 2**27; blocks = [torch.empty(n, dtype=torch.int64, device=dev) for _ in range(max(1, free // (8 * n) - 2))]
    base, bad = torch.arange(n, device=dev) * 0x5DEECE66D + 0xB, 0
    for flip in (0, -1):
        for k, b in enumerate(blocks): b.copy_(base).add_(k).bitwise_xor_(flip)
        if plant == "memory": blocks[-1][12345] ^= 1 << 40
        for k, b in enumerate(blocks): bad = bad + ((b.bitwise_xor_(flip).sub_(k)) != base).sum()
    return {"gib": len(blocks) * n * 8 / 2**30, "wrong_words": int(bad)}


def judge_answers(res, mem, model, torch_version, golden):
    find, peers = [], golden.get(f"{model} | torch {torch_version}")
    flaky = [k for k, r in res.items() if r["wrong_runs"]]
    if flaky:
        find.append((REJECT, f"Wrong or changing answers in: {', '.join(flaky)}", "Same input, same code, wrong or changing result. If a second card of this model shows the same thing, suspect software."))
    if peers:
        off = [k for k, r in res.items() if r["kind"] == "peer" and k in peers["digests"] and r["digest"] != peers["digests"][k]]
        if off: find.append((REJECT if peers["cards"] >= 3 else ASK, f"Answers differ from {peers['cards']} other card(s) in: {', '.join(off)}", "Rerun on a second card with the same software to confirm."))
    else:
        find.append((ASK, "No reference answers for this model and torch version", "Repeats were compared with each other and basic maths with the CPU, but not with other cards."))
    if mem["wrong_words"]: find.append((REJECT, f"{mem['wrong_words']} memory words read back wrong", f"In {mem['gib']:.0f} GiB tested."))
    return find


# ---------------------------------------------------------------- report
def run(gpu=0, soak=15, answer_seconds=15, plant=None):
    import torch
    load = lambda f: json.loads((HERE / f).read_text()) if (HERE / f).exists() else {}
    t0, smi, dev = time.time(), read_smi(gpu), f"cuda:{gpu}"
    torch.cuda.set_device(gpu)
    facts, find = history(smi)
    s = Sampler(gpu)
    speed = measure_speed(torch, dev, s, soak)
    find += judge_speed(speed, smi, load("fleet.json"))
    answers, mem = check_answers(torch, dev, answer_seconds, plant), check_memory(torch, dev, plant=plant)
    find += judge_answers(answers, mem, smi["/product_name"], str(torch.__version__), load("golden.json"))
    s.stop.set(); s.t.join()
    after, _ = read_smi(gpu), None
    for k, v in after.items():
        if "ecc_errors/volatile" in k and num(v) and num(v) > (num(smi.get(k)) or 0):
            find.append((REJECT if "uncorr" in k else ASK, f"New memory errors during the test: {k.split('/')[-1]} {v}", "The load provoked them."))
    order = [OK, ASK, REJECT]
    return {"model": smi["/product_name"], "uuid": smi["/uuid"], "torch": str(torch.__version__), "facts": facts, "speed": speed, "answers": answers, "memory": mem,
            "findings": find, "verdict": max([OK] + [f[0] for f in find], key=order.index), "seconds": round(time.time() - t0, 1), "smi": smi}


def show(r):
    s, a = r["speed"], r["answers"]
    print(f"\n{r['model']}  {r['uuid']}\nVERDICT: {r['verdict'].upper()}   ({r['seconds']} s)\n")
    for lvl, what, why in sorted(r["findings"], key=lambda f: [REJECT, ASK, OK].index(f[0])): print(f"  [{lvl}] {what}\n        {why}")
    print("\nHistory: " + "; ".join(f"{k}: {v}" for k, v in r["facts"].items()))
    print(f"Speed:   {s['fp16_tflops_start']} TFLOP/s FP16 at {s['start']['mhz']} MHz, {s['start']['watts']} W, {s['start']['temp']} C; after soak {s['fp16_tflops_end']} at {s['end']['temp']} C")
    print(f"         memory {s['mem_gbps']} GB/s; host {s['to_gpu_gbps']} in, {s['from_gpu_gbps']} out (Gen{s['link_gen']} x{s['link_width']})")
    print(f"Answers: {len(a)} kinds of maths, {sum(x['runs'] for x in a.values())} runs, {sum(x['wrong_runs'] for x in a.values())} wrong; {r['memory']['gib']:.0f} GiB memory, {r['memory']['wrong_words']} wrong words")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gpu", type=int, default=0); p.add_argument("--json"); p.add_argument("--plant")
    p.add_argument("--soak", type=float, default=15); p.add_argument("--answer-seconds", type=float, default=15)
    o = p.parse_args(); r = run(o.gpu, o.soak, o.answer_seconds, o.plant); show(r)
    if o.json: Path(o.json).write_text(json.dumps(r, indent=1))
    raise SystemExit({OK: 0, ASK: 1, REJECT: 2}[r["verdict"]])
