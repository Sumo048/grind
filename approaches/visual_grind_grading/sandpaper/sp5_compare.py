"""Combine sp4_{supcon,rnc,reg}.json into one methods x tasks table + verdicts.
Run after all three method jsons exist."""
from __future__ import annotations
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
METHODS = ["supcon", "rnc", "reg"]
NAMES = {"supcon": "SupCon", "rnc": "RNC", "reg": "Regression"}

# verdict thresholds [INFERRED]
STRONG = 0.70      # |rho| considered "orders / invariant"
FOAM_HI = 0.50     # foam |rho| above this = foam itself orders by grit -> nuisance risk
FOAM_GAP = 0.20    # seam must beat foam by at least this to trust the sample signal


def load():
    out = {}
    for m in METHODS:
        p = HERE / f"sp4_{m}.json"
        if p.exists():
            out[m] = json.loads(p.read_text())
    return out


def verdict(r):
    t1 = abs(r["task1_seam"]["rho"]); sig = r["task1_seam"]["perm_p"] < 0.05
    foam = abs(r["task2b_foam"]["rho"])
    inter = abs(r["task2a_interleaved"]["rho_mean"])
    orders = t1 >= STRONG and sig
    invariant = inter >= STRONG
    foam_clean = foam < FOAM_HI and (t1 - foam) >= FOAM_GAP
    if orders and invariant and foam_clean:
        v = "GREEN"
    elif orders and (invariant or foam_clean):
        v = "YELLOW"
    else:
        v = "RED"
    reasons = []
    reasons.append(f"orders={'Y' if orders else 'N'}(|ρ|={t1:.2f},p={r['task1_seam']['perm_p']})")
    reasons.append(f"interleaved-invariant={'Y' if invariant else 'N'}(|ρ|={inter:.2f})")
    reasons.append(f"foam-clean={'Y' if foam_clean else 'N'}(foam|ρ|={foam:.2f} vs seam {t1:.2f})")
    return v, "; ".join(reasons)


def main():
    R = load()
    if not R:
        print("no sp4_*.json yet"); return
    rows = []
    hdr = ["method", "T1 seam ρ", "T1 perm_p", "T2b foam ρ", "T2a contig ρ",
           "T2a INTERLEAVED ρ", "T2c angle acc (chance)", "T3 pred-vs-Ra ρ", "VERDICT"]
    verds = {}
    for m in METHODS:
        if m not in R: continue
        r = R[m]; v, why = verdict(r); verds[m] = (v, why)
        rows.append([
            NAMES[m],
            f"{r['task1_seam']['rho']:+.2f}",
            f"{r['task1_seam']['perm_p']}",
            f"{r['task2b_foam']['rho']:+.2f}",
            f"{r['task2a_contig']['rho_mean']:+.2f}",
            f"{r['task2a_interleaved']['rho_mean']:+.2f}",
            f"{r['task2c_angle_probe']['angle_acc']:.2f} ({r['task2c_angle_probe']['chance']:.2f})",
            f"{r['task3_ra']['rho_pred_vs_Ra']:+.2f}",
            v,
        ])
    # markdown table
    def md(row): return "| " + " | ".join(row) + " |"
    lines = [md(hdr), md(["---"] * len(hdr))] + [md(r) for r in rows]
    table = "\n".join(lines)
    print(table)
    print()
    for m in METHODS:
        if m in verds:
            print(f"{NAMES[m]:11s} -> {verds[m][0]:6s}  {verds[m][1]}")
    (HERE / "sp5_comparison.json").write_text(json.dumps(
        {m: {"verdict": verds[m][0], "why": verds[m][1], **R[m]} for m in R}, indent=2))
    (HERE / "sp5_comparison.md").write_text("# Sandpaper method comparison\n\n" + table + "\n")
    print("\nwrote sp5_comparison.json / .md")


if __name__ == "__main__":
    main()
