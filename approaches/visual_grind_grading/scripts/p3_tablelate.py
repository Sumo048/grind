"""Fill the missing deep-CNN confound baseline: table, normgray, late(6-11)."""
import importlib.util, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "approaches/visual_grind_grading/outputs"
spec = importlib.util.spec_from_file_location("p3d", Path(__file__).parent / "p3_deep.py")
# p3_deep runs experiments on import; avoid by reading source minus the run block
src = open(Path(__file__).parent / "p3_deep.py").read().split("ALL, EARLY, LATE = set")[0]
g = {"__file__": str(Path(__file__).parent / "p3_deep.py"), "__name__": "lib"}
exec(compile(src, "p3_deep.py", "exec"), g)
LATE = set(range(6, 12)); EARLY = set(range(6))
rf_l, rp_l, sc_l, ps_l = g["deep_supervised"]("table", LATE, "norm")
print(f"deepA_table_norm_late   rho_frame {rf_l:+.3f}  rho_pass {rp_l:+.3f}")
r = json.load(open(OUT / "p3_deep_results.json"))
r["deepA_table_norm_late"] = {"rho_frame": rf_l, "rho_pass": rp_l, "scores": sc_l, "passes": ps_l}
json.dump(r, open(OUT / "p3_deep_results.json", "w"), indent=2)
print("updated p3_deep_results.json")
