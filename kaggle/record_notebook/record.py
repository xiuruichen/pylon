"""Verify the Pylon forecast archive and print its headline tables. Runs on Kaggle with the dataset raytrades/pylon-forecast-record attached."""
import hashlib
import json
from pathlib import Path

ROOT = next(p for p in (Path("/kaggle/input/pylon-forecast-record"), Path("/kaggle/input/datasets/raytrades/pylon-forecast-record"), Path(".")) if p.exists())

print("== archive integrity ==")
for folder in ("live", "games", "replay"):
    d = ROOT / "forecasts" / folder
    bad = 0
    n = 0
    for line in (d / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(None, 1)
        name = name.strip().lstrip("*")
        n += 1
        if hashlib.sha256((d / name).read_bytes()).hexdigest() != digest:
            bad += 1
    print(f"{folder:7s} files {n:3d}  mismatches {bad}")

print("\n== final test 2022-2025 (fantasy model against baselines; mean absolute error, lower is better) ==")
final = json.loads((ROOT / "results" / "final_test_2022_2025.json").read_text())
for name, v in sorted(final["leaderboard"].items(), key=lambda kv: kv[1] if isinstance(kv[1], (int, float)) else kv[1].get("mae", 9)):
    print(f"{name:20s}", v if isinstance(v, (int, float)) else v.get("mae"))
print("\npaired differences in MAE with 95% bootstrap intervals:")
for k, v in final["mae_diff_ci95"].items():
    print(f"{k:42s}", [round(x, 4) for x in v])

print("\n== Bayesian rating filter variants (prequential log predictive density) ==")
b = json.loads((ROOT / "results" / "bayes_ratings.json").read_text())
print(b["mean_lpd"])
print({k: (round(v["mean_diff"], 4), [round(x, 4) for x in v["ci95"]]) for k, v in b["dynamic_minus"].items()})

print("\n== fourth-down MDP against coaches ==")
m = json.loads((ROOT / "results" / "decisions_mdp.json").read_text())["comparison"]
print({k: round(v, 3) for k, v in m.items() if not isinstance(v, dict)})
