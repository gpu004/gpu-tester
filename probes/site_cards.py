"""Write site/cards.js from results/modal.jsonl. Leaves out serials, UUIDs, clouds and locations: the site is public."""
import collections, json, re, statistics
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
R = [json.loads(l) for l in open(ROOT / "results/modal.jsonl")]
num = lambda s: float(m[0]) if (m := re.match(r"[-\d.]+", s or "")) else 0
SHORT = {"Tesla T4": "T4", "H100 80GB HBM3": "H100", "B300 SXM6 AC": "B300", "A100-SXM4-40GB": "A100 40GB", "A100-SXM4-80GB": "A100 80GB",
         "RTX PRO 6000 Blackwell Server Edition": "RTX PRO 6000"}
ORDER = ["T4", "A10", "L4", "L40S", "A100 40GB", "A100 80GB", "A100 80GB PCIe", "H100", "H200", "RTX PRO 6000", "B200", "B300"]
by = collections.defaultdict(list)
for r in R:
    n = r["smi"]["/product_name"].replace("NVIDIA ", "")
    by[SHORT.get(n, n)].append(r)
assert set(by) == set(ORDER), set(by) ^ set(ORDER)
out = []
for model in ORDER:
    mid = statistics.median(r["fp16"]["tflops"] for r in by[model])
    for r in by[model]:
        s = r["smi"]
        ecc = {k: num(v) for k, v in s.items() if "ecc_errors/aggregate/" in k}
        c = "/clocks_event_reasons_counters/clocks_event_reasons_counters_"
        up = num(s["/gpu_uptime"])
        hot = sum(num(s.get(c + k)) for k in ("sw_therm_slowdown", "hw_therm_slowdown")) / 1e6
        out.append(dict(
            m=model, n=len(by[model]), days=round(num(s["/inforom_time_data/time_run"]) / 86400),
            speed=round((r["fp16"]["tflops"] / mid - 1) * 100), tflops=round(r["fp16"]["tflops"]), temp=r["fp16"]["temp"],
            unc=int(sum(v for k, v in ecc.items() if k.endswith("dram_uncorrectable"))),
            cor=int(sum(v for k, v in ecc.items() if k.endswith("dram_correctable"))),
            hot=round(100 * hot / up) if up else 0))
(ROOT / "site/cards.js").write_text("// Made by probes/site_cards.py\nconst CARDS=" + json.dumps(out, separators=(",", ":")) + ";\n")
print(len(out), [x for x in out if x["unc"] or x["cor"] or x["hot"] or x["speed"] <= -8])
