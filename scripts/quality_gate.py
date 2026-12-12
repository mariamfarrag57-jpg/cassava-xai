"""Post-study release check used by CI (MLOps: a model only ships if it passes).

Reads reports/final_metrics.json (written by the notebook) and the thresholds in
configs/config.yaml. Exits with code 1 if any check fails, which fails the
GitHub Actions job and blocks the pull request.
"""

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
cfg = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text(encoding="utf8"))[
    "quality_gate"
]
path = ROOT / "reports" / "final_metrics.json"
if not path.exists():
    print(
        f"FAIL: {path} not found. Run the notebook and commit reports/final_metrics.json."
    )
    sys.exit(1)
m = json.loads(path.read_text(encoding="utf8"))

if m.get("mode") != "full":
    sys.exit("Only a full study qualifies for release")
checks = [
    ("test macro F1", m["test"]["macro_f1"], ">=", cfg["min_macro_f1"]),
    (
        "worst per-class F1",
        min(v["f1"] for v in m["test"]["per_class"].values()),
        ">=",
        cfg["min_per_class_f1"],
    ),
    ("model size (MB, .keras)", m["efficiency"]["keras_mb"], "<=", cfg["max_model_mb"]),
    (
        "CPU latency (ms/image, TFLite)",
        m["efficiency"]["tflite_fp32_cpu_ms"],
        "<=",
        cfg["max_cpu_ms"],
    ),
]
ok = True
for name, value, op, thr in checks:
    passed = value >= thr if op == ">=" else value <= thr
    ok &= passed
    print(f"{'PASS' if passed else 'FAIL'}: {name} = {value:.4f} (must be {op} {thr})")
print("Quality gate:", "PASSED" if ok else "FAILED")
sys.exit(0 if ok else 1)
