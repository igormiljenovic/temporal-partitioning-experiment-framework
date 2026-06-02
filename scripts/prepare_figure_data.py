from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: List[Dict[str, str]], fieldnames: List[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def f(row: Dict[str, str], key: str) -> float:
    return float(row[key])


def i(row: Dict[str, str], key: str) -> int:
    return int(float(row[key]))


def choose_best_lambda(rows: List[Dict[str, str]], remote_cost: float) -> List[Dict[str, str]]:
    grouped: Dict[Tuple[str, str, int, str], List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        if f(row, "remote_cost") != remote_cost:
            continue
        key = (row["dataset"], row["workload"], i(row, "k"), row["method"])
        grouped[key].append(row)

    chosen: List[Dict[str, str]] = []
    for _, candidates in grouped.items():
        chosen.append(min(candidates, key=lambda r: f(r, "avg_query_cost_mean")))
    return chosen


def fig_cost_by_workload(rows: List[Dict[str, str]], methods: List[str], max_imbalance: float) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    grouped = defaultdict(list)
    for row in rows:
        if row["method"] not in methods:
            continue
        if f(row, "partition_imbalance_mean") > max_imbalance:
            continue
        key = (row["dataset"], row["workload"], row["method"])
        grouped[key].append(row)

    for (dataset, workload, method), entries in grouped.items():
        out.append(
            {
                "dataset": dataset,
                "workload": workload,
                "method": method,
                "avg_query_cost_mean": f"{sum(f(r, 'avg_query_cost_mean') for r in entries)/len(entries):.6f}",
                "remote_ratio_mean": f"{sum(f(r, 'remote_ratio_mean') for r in entries)/len(entries):.6f}",
            }
        )

    out.sort(key=lambda r: (r["dataset"], r["workload"], r["method"]))
    return out


def fig_tradeoff(rows: List[Dict[str, str]], max_imbalance: float) -> List[Dict[str, str]]:
    grouped = defaultdict(list)
    for row in rows:
        if f(row, "partition_imbalance_mean") > max_imbalance:
            continue
        grouped[row["method"]].append(row)

    out: List[Dict[str, str]] = []
    for method, entries in grouped.items():
        out.append(
            {
                "method": method,
                "avg_query_cost_mean": f"{sum(f(r, 'avg_query_cost_mean') for r in entries)/len(entries):.6f}",
                "avg_remote_ratio_mean": f"{sum(f(r, 'remote_ratio_mean') for r in entries)/len(entries):.6f}",
                "avg_imbalance_mean": f"{sum(f(r, 'partition_imbalance_mean') for r in entries)/len(entries):.6f}",
            }
        )
    out.sort(key=lambda r: float(r["avg_query_cost_mean"]))
    return out


def fig_lambda_sensitivity(rows: List[Dict[str, str]], dataset: str, workload: str, k: int, method: str) -> List[Dict[str, str]]:
    out = []
    selected = [
        r
        for r in rows
        if r["dataset"] == dataset and r["workload"] == workload and i(r, "k") == k and r["method"] == method
    ]
    selected.sort(key=lambda r: f(r, "lambda_decay"))
    for r in selected:
        out.append(
            {
                "lambda_decay": r["lambda_decay"],
                "avg_query_cost_mean": r["avg_query_cost_mean"],
                "avg_query_cost_ci95": r["avg_query_cost_ci95"],
                "remote_ratio_mean": r["remote_ratio_mean"],
                "remote_ratio_ci95": r["remote_ratio_ci95"],
                "partition_imbalance_mean": r["partition_imbalance_mean"],
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare figure-ready CSVs")
    parser.add_argument("--aggregated", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--remote-cost", type=float, default=10.0)
    parser.add_argument("--max-imbalance", type=float, default=1.2)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    aggregated = read_csv(Path(args.aggregated))
    best_lambda_rows = choose_best_lambda(aggregated, args.remote_cost)

    cost_rows = fig_cost_by_workload(
        best_lambda_rows,
        methods=["hash", "structure_greedy", "temporal_aware", "temporal_no_activity_order"],
        max_imbalance=args.max_imbalance,
    )
    tradeoff_rows = fig_tradeoff(best_lambda_rows, args.max_imbalance)
    lambda_rows = fig_lambda_sensitivity(
        aggregated,
        dataset="temporal_drift",
        workload="recent",
        k=8,
        method="temporal_aware",
    )

    write_csv(
        out_dir / "fig_cost_by_workload.csv",
        cost_rows,
        ["dataset", "workload", "method", "avg_query_cost_mean", "remote_ratio_mean"],
    )
    write_csv(
        out_dir / "fig_tradeoff_cost_imbalance.csv",
        tradeoff_rows,
        ["method", "avg_query_cost_mean", "avg_remote_ratio_mean", "avg_imbalance_mean"],
    )
    write_csv(
        out_dir / "fig_lambda_sensitivity_temporal_drift_recent_k8.csv",
        lambda_rows,
        [
            "lambda_decay",
            "avg_query_cost_mean",
            "avg_query_cost_ci95",
            "remote_ratio_mean",
            "remote_ratio_ci95",
            "partition_imbalance_mean",
        ],
    )

    print(f"Wrote: {out_dir / 'fig_cost_by_workload.csv'}")
    print(f"Wrote: {out_dir / 'fig_tradeoff_cost_imbalance.csv'}")
    print(f"Wrote: {out_dir / 'fig_lambda_sensitivity_temporal_drift_recent_k8.csv'}")


if __name__ == "__main__":
    main()
