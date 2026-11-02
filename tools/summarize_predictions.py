"""Summarize one fold's saved inference results without exporting case-level data."""
import argparse
import json
import math
from pathlib import Path


def summarize(payload):
    rows = payload.get("results")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Prediction results must be a non-empty list")
    passed = {"porta": 0, "carina": 0, "both": 0}
    missing = {"porta": 0, "carina": 0}
    for row in rows:
        flags = []
        for key, name, threshold in (("porta", "PORTA", 5.0), ("carina", "CARINA", 5.8)):
            entry = row.get("metrics", {}).get(name)
            if entry is None:
                missing[key] += 1
                flags.append(False)
                continue
            error = float(entry["error_mm"]["euclidean"])
            if not math.isfinite(error) or error < 0:
                raise ValueError("Invalid landmark error")
            flag = error <= threshold
            passed[key] += flag
            flags.append(flag)
        passed["both"] += all(flags)
    return {"images": len(rows), "passed": passed, "missing_detections": missing,
            "pass_rates": {key: value / len(rows) for key, value in passed.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="One predictions_best.json")
    args = parser.parse_args()
    payload = json.loads(args.predictions.read_text(encoding="utf-8"))
    print(json.dumps(summarize(payload), indent=2))


if __name__ == "__main__":
    main()
