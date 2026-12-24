"""python -m telemetry_rca.simulate --out data"""

import argparse
import json
from pathlib import Path

from telemetry_rca.simulate.generator import generate


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--clean-days", type=int, default=5)
    ap.add_argument("--faults", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=Path("data"))
    args = ap.parse_args()
    metrics, logs, labels = generate(args.days, args.faults, args.clean_days, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    metrics.to_parquet(args.out / "metrics.parquet", index=False)
    logs.to_parquet(args.out / "logs.parquet", index=False)
    (args.out / "labels.json").write_text(json.dumps(labels, indent=1))
    print(f"{len(metrics):,} metric points, {len(logs):,} log events, {args.faults} faults")


if __name__ == "__main__":
    main()
