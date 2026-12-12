"""Run the same steps as the Colab notebook. Smoke mode is the default."""

import argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cassava import workflow as W

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--full", action="store_true")
    group.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", default="outputs")
    args = parser.parse_args()
    cfg, out = W.setup(args.out, "full" if args.full else "smoke")
    data = W.P.prepare_data(cfg, out)
    print(data["counts"])
    rows = W.run_grid(cfg, data, out)
    print(W.freeze(rows, cfg, out))
    print(W.evaluate(cfg, data, out, rows))
    print(W.register(cfg, data, out, rows))
    print(W.explain(cfg, data, out)["summary"])
    print(W.finish(cfg, data, out, rows))
