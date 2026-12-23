"""Compare saved enterprise evaluation reports without rerunning queries."""

import argparse
import json
from pathlib import Path


REPORT_DIR = Path("data/evaluation_runs")
METRICS = (
    "recall_at_5", "mrr", "context_precision", "answer_accuracy",
    "citation_accuracy", "no_answer_accuracy", "acl_leak_count",
    "latency_p50_ms", "latency_p95_ms", "average_evidence_count",
    "average_total_tokens", "estimated_total_cost",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="*", type=Path)
    parser.add_argument("--split", choices=("dev", "test"), default="test")
    args = parser.parse_args()
    paths = args.reports or sorted(REPORT_DIR.glob("*.json"))[-5:]
    if not paths:
        raise SystemExit("No evaluation reports found.")
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    print("label\t" + "\t".join(METRICS))
    for report in reports:
        metrics = report["metrics"].get(args.split)
        if metrics is None:
            continue
        values = ["-" if metrics.get(name) is None else str(round(metrics[name], 4)) for name in METRICS]
        print(f"{report['label']}\t" + "\t".join(values))


if __name__ == "__main__":
    main()
