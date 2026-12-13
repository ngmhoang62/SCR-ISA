"""Macro-F1 for explicit and implicit samples (Sections 4.1–4.2)."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from sklearn.metrics import f1_score

from src.core.analyzer import INVALID_LABEL, LABELS


def evaluate_results(rows):
    report = {}
    for subset, is_implicit in (("ESA", False), ("ISA", True)):
        samples = [row for row in rows if row["Is_Implicit"] == is_implicit]
        summary = {
            "samples": len(samples),
            "invalid_predictions": sum(row["Predicted_Sentiment"] == INVALID_LABEL for row in samples),
            "macro_f1": None,
        }
        if samples:
            summary["macro_f1"] = float(f1_score(
                [row["Original_Sentiment"].title() for row in samples],
                [row["Predicted_Sentiment"].title() for row in samples],
                labels=LABELS,
                average="macro",
                zero_division=0,
            ))
            for field in ("Input_Tokens", "Output_Tokens", "Inference_Latency_MS"):
                values = [float(row[field]) for row in samples if row.get(field) not in (None, "")]
                summary[f"mean_{field.lower()}"] = mean(values) if values else None
        report[subset] = summary
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    with args.predictions.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        flag = row["Is_Implicit"].strip().lower()
        if flag not in {"true", "false"}:
            raise ValueError(f"Invalid Is_Implicit flag: {flag!r}")
        row["Is_Implicit"] = flag == "true"
        if row["Original_Sentiment"].title() not in LABELS:
            raise ValueError(f"Invalid ground truth: {row['Original_Sentiment']!r}")
        if row["Predicted_Sentiment"].title() not in (*LABELS, INVALID_LABEL):
            raise ValueError(f"Invalid prediction: {row['Predicted_Sentiment']!r}")
    print(json.dumps(evaluate_results(rows), indent=2))


if __name__ == "__main__":
    main()
