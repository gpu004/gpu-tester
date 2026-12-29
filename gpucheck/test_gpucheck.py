"""uv run --with torch==2.10.0 --with numpy python gpucheck/test_gpucheck.py   (no GPU needed)"""
import json
from pathlib import Path
import torch
import gpucheck as g

rows = [json.loads(l)["smi"] for l in (Path(__file__).parent.parent / "results/modal.jsonl").read_text().splitlines()]
levels = lambda smi: [f[0] for f in g.history(smi)[1]]

# Real readings: nothing on 68 rented cards should be a reject.
flagged = {s["/uuid"][4:12]: g.history(s)[1] for s in rows if g.history(s)[1]}
for u, f in flagged.items(): print(u, [x[1] for x in f])
assert not any(g.REJECT in levels(s) for s in rows)

# Plant each fault in a real healthy H100 reading.
h = next(s for s in rows if "H100" in s["/product_name"] and not g.history(s)[1])
for key, val, want in (("/ecc_errors/volatile/sram_uncorrectable_secded", "1", g.REJECT), ("/ecc_errors/volatile/dram_uncorrectable", "1", g.REJECT),
                       ("/ecc_errors/aggregate/sram_uncorrectable_parity", "3", g.ASK), ("/remapped_rows/remapped_row_failure", "Yes", g.REJECT),
                       ("/remapped_rows/remapped_row_pending", "Yes", g.ASK), ("/ecc_errors/aggregate/sram_threshold_exceeded", "Yes", g.REJECT),
                       ("/ecc_errors/unrepairable_memory", "Yes", g.REJECT), ("/gpu_recovery_action", "Reset", g.REJECT)):
    assert key in h, key
    assert levels({**h, key: val}) == [want], (key, levels({**h, key: val}))

# Replay the 68 saved cards through the speed rules, then H100 host links measured earlier (GB/s in, out).
fleet = json.loads((Path(__file__).parent / "fleet.json").read_text())
def speed(r, to, frm):
    f, l = r["fp16"], "/pci/pci_gpu_link_info/"
    now = {"mhz": f["mhz"], "temp": f["temp"], "watts": f["watts"], "reasons": 0}
    for x in f["reasons"]: now["reasons"] |= int(x, 16)
    return {"fp16_tflops_start": f["tflops"], "fp16_tflops_end": None, "start": now, "end": now, "mem_gbps": r["mem_gbps"], "to_gpu_gbps": to, "from_gpu_gbps": frm,
            "link_gen": int(r["smi"][l + "pcie_gen/max_link_gen"]), "link_width": int(r["smi"][l + "link_widths/current_link_width"][:-1])}
raw = [json.loads(l) for l in (Path(__file__).parent.parent / "results/modal.jsonl").read_text().splitlines()]
for r in raw:
    f = [x[1] for x in g.judge_speed(speed(r, r["h2d_gbps"], r["h2d_gbps"]), r["smi"], fleet) if "Too few" not in x[1] and "PCIe link is" not in x[1]]
    if f: print(r["smi"]["/product_name"], r["smi"]["/uuid"][4:12], r["cloud"][15:], f)
r = next(r for r in raw if "H100" in r["smi"]["/product_name"])
slow = lambda to, frm: any("Host copies" in x[1] for x in g.judge_speed(speed(r, to, frm), r["smi"], fleet))
assert slow(14.5, 1.9) and slow(14.5, 7.0) and not slow(55.3, 55.0)

# Answer checks on the CPU: clean first, then one flipped bit in one run of several cases.
torch.set_num_threads(4); torch.manual_seed(0)
full = g.make_cases
keep = lambda n: n in ("sort", "scatter", "bincount") or n.endswith("x1") and "attention" not in n and "matmul" not in n
g.make_cases = lambda t, d: {k: v for k, v in full(t, d).items() if keep(k)}
clean = g.check_answers(torch, "cpu", 0)
assert not any(r["wrong_runs"] for r in clean.values())
for case in ("sort", "float64 divide x1", "exp x1", "rmsnorm x1"):
    r = g.check_answers(torch, "cpu", 0, plant=case)
    assert [k for k, v in r.items() if v["wrong_runs"]] == [case], case
assert g.check_memory(torch, "cpu", 4 * 2**30)["wrong_words"] == 0
assert g.check_memory(torch, "cpu", 4 * 2**30, "memory")["wrong_words"] == 2
print("all passed;", len(clean), "cases checked here")
