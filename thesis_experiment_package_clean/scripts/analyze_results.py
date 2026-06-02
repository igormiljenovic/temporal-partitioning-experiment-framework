from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def to_float(row: Dict[str, str], key: str) -> float:
    return float(row[key])


def to_int(row: Dict[str, str], key: str) -> int:
    return int(float(row[key]))


def write_csv(path: Path, rows: List[Dict[str, str]], fieldnames: List[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def collapse_best_lambda_per_method(rows: List[Dict[str, str]], remote_cost: float) -> List[Dict[str, str]]:
    grouped: Dict[Tuple[str, str, int, str], List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        if to_float(row, "remote_cost") != remote_cost:
            continue
        key = (row["dataset"], row["workload"], to_int(row, "k"), row["method"])
        grouped[key].append(row)

    collapsed: List[Dict[str, str]] = []
    for _, candidates in grouped.items():
        collapsed.append(min(candidates, key=lambda r: to_float(r, "avg_query_cost_mean")))
    return collapsed


def best_method_per_condition(rows: List[Dict[str, str]], remote_cost: float) -> List[Dict[str, str]]:
    collapsed = collapse_best_lambda_per_method(rows, remote_cost)
    grouped: Dict[Tuple[str, str, int], List[Dict[str, str]]] = defaultdict(list)
    for row in collapsed:
        grouped[(row["dataset"], row["workload"], to_int(row, "k"))].append(row)

    out: List[Dict[str, str]] = []
    for key, candidates in grouped.items():
        best = min(candidates, key=lambda r: to_float(r, "avg_query_cost_mean"))
        dataset, workload, k = key
        out.append(
            {
                "dataset": dataset,
                "workload": workload,
                "k": str(k),
                "best_method": best["method"],
                "best_lambda": best["lambda_decay"],
                "best_avg_query_cost": best["avg_query_cost_mean"],
                "best_remote_ratio": best["remote_ratio_mean"],
                "best_imbalance": best["partition_imbalance_mean"],
            }
        )
    out.sort(key=lambda r: (r["dataset"], r["workload"], int(r["k"])))
    return out


def best_feasible_method_per_condition(
    rows: List[Dict[str, str]],
    remote_cost: float,
    max_imbalance: float,
) -> List[Dict[str, str]]:
    collapsed = collapse_best_lambda_per_method(rows, remote_cost)
    grouped: Dict[Tuple[str, str, int], List[Dict[str, str]]] = defaultdict(list)
    for row in collapsed:
        grouped[(row["dataset"], row["workload"], to_int(row, "k"))].append(row)

    out: List[Dict[str, str]] = []
    for key, candidates in grouped.items():
        feasible = [r for r in candidates if to_float(r, "partition_imbalance_mean") <= max_imbalance]
        if not feasible:
            continue
        best = min(feasible, key=lambda r: to_float(r, "avg_query_cost_mean"))
        dataset, workload, k = key
        out.append(
            {
                "dataset": dataset,
                "workload": workload,
                "k": str(k),
                "best_feasible_method": best["method"],
                "best_feasible_lambda": best["lambda_decay"],
                "best_feasible_avg_query_cost": best["avg_query_cost_mean"],
                "best_feasible_remote_ratio": best["remote_ratio_mean"],
                "best_feasible_imbalance": best["partition_imbalance_mean"],
            }
        )
    out.sort(key=lambda r: (r["dataset"], r["workload"], int(r["k"])))
    return out


def aggregate_method_rank(rows: List[Dict[str, str]], remote_cost: float) -> List[Dict[str, str]]:
    collapsed = collapse_best_lambda_per_method(rows, remote_cost)
    grouped: Dict[Tuple[str, str, int], List[Dict[str, str]]] = defaultdict(list)
    for row in collapsed:
        grouped[(row["dataset"], row["workload"], to_int(row, "k"))].append(row)

    wins = defaultdict(int)
    total = defaultdict(int)
    for _, candidates in grouped.items():
        if not candidates:
            continue
        best = min(candidates, key=lambda r: to_float(r, "avg_query_cost_mean"))
        best_cost = to_float(best, "avg_query_cost_mean")
        for row in candidates:
            method = row["method"]
            total[method] += 1
            if abs(to_float(row, "avg_query_cost_mean") - best_cost) < 1e-9:
                wins[method] += 1

    out = []
    for method in sorted(total.keys()):
        out.append(
            {
                "method": method,
                "wins": str(wins[method]),
                "total_conditions": str(total[method]),
                "win_rate": f"{(wins[method] / total[method]) if total[method] else 0.0:.6f}",
            }
        )
    return out


def aggregate_method_rank_constrained(
    rows: List[Dict[str, str]],
    remote_cost: float,
    max_imbalance: float,
) -> List[Dict[str, str]]:
    collapsed = collapse_best_lambda_per_method(rows, remote_cost)
    grouped: Dict[Tuple[str, str, int], List[Dict[str, str]]] = defaultdict(list)
    for row in collapsed:
        grouped[(row["dataset"], row["workload"], to_int(row, "k"))].append(row)

    wins = defaultdict(int)
    feasible_counts = defaultdict(int)
    for _, candidates in grouped.items():
        feasible = [r for r in candidates if to_float(r, "partition_imbalance_mean") <= max_imbalance]
        if not feasible:
            continue
        best = min(feasible, key=lambda r: to_float(r, "avg_query_cost_mean"))
        best_cost = to_float(best, "avg_query_cost_mean")

        for row in feasible:
            method = row["method"]
            feasible_counts[method] += 1
            if abs(to_float(row, "avg_query_cost_mean") - best_cost) < 1e-9:
                wins[method] += 1

    out = []
    for method in sorted(feasible_counts.keys()):
        total = feasible_counts[method]
        out.append(
            {
                "method": method,
                "wins": str(wins[method]),
                "total_feasible_conditions": str(total),
                "win_rate": f"{(wins[method] / total) if total else 0.0:.6f}",
            }
        )
    return out


def summarize_vs_hash(improvement_rows: List[Dict[str, str]], remote_cost: float) -> List[Dict[str, str]]:
    grouped_best: Dict[Tuple[str, str, int, str], Dict[str, str]] = {}
    for row in improvement_rows:
        if to_float(row, "remote_cost") != remote_cost:
            continue
        key = (row["dataset"], row["workload"], to_int(row, "k"), row["method"])
        if key not in grouped_best:
            grouped_best[key] = row
            continue
        if to_float(row, "cost_reduction_vs_hash_pct") > to_float(grouped_best[key], "cost_reduction_vs_hash_pct"):
            grouped_best[key] = row

    sums = defaultdict(float)
    counts = defaultdict(int)
    sums_remote = defaultdict(float)
    sums_imb = defaultdict(float)

    for row in grouped_best.values():
        method = row["method"]
        sums[method] += to_float(row, "cost_reduction_vs_hash_pct")
        sums_remote[method] += to_float(row, "remote_ratio_reduction_vs_hash_pct")
        sums_imb[method] += to_float(row, "imbalance_mean")
        counts[method] += 1

    out = []
    for method in sorted(counts.keys()):
        n = counts[method]
        out.append(
            {
                "method": method,
                "n": str(n),
                "avg_cost_reduction_vs_hash_pct": f"{sums[method] / n:.6f}",
                "avg_remote_ratio_reduction_vs_hash_pct": f"{sums_remote[method] / n:.6f}",
                "avg_imbalance": f"{sums_imb[method] / n:.6f}",
            }
        )
    out.sort(key=lambda r: float(r["avg_cost_reduction_vs_hash_pct"]), reverse=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze full experiment outputs")
    parser.add_argument("--aggregated", default="results/full/aggregated_results.csv")
    parser.add_argument("--improvement", default="results/full/improvement_vs_hash.csv")
    parser.add_argument("--out-dir", default="results/full")
    parser.add_argument("--remote-cost", type=float, default=10.0)
    parser.add_argument("--max-imbalance", type=float, default=1.2)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    aggregated_rows = read_csv(Path(args.aggregated))
    improvement_rows = read_csv(Path(args.improvement))

    best_rows = best_method_per_condition(aggregated_rows, args.remote_cost)
    best_feasible_rows = best_feasible_method_per_condition(
        aggregated_rows,
        args.remote_cost,
        args.max_imbalance,
    )
    rank_rows = aggregate_method_rank(aggregated_rows, args.remote_cost)
    constrained_rank_rows = aggregate_method_rank_constrained(
        aggregated_rows,
        args.remote_cost,
        args.max_imbalance,
    )
    avg_impr_rows = summarize_vs_hash(improvement_rows, args.remote_cost)

    write_csv(
        out_dir / "best_method_by_condition.csv",
        best_rows,
        [
            "dataset",
            "workload",
            "k",
            "best_method",
            "best_lambda",
            "best_avg_query_cost",
            "best_remote_ratio",
            "best_imbalance",
        ],
    )
    write_csv(
        out_dir / "best_feasible_method_by_condition.csv",
        best_feasible_rows,
        [
            "dataset",
            "workload",
            "k",
            "best_feasible_method",
            "best_feasible_lambda",
            "best_feasible_avg_query_cost",
            "best_feasible_remote_ratio",
            "best_feasible_imbalance",
        ],
    )
    write_csv(
        out_dir / "method_win_rates.csv",
        rank_rows,
        ["method", "wins", "total_conditions", "win_rate"],
    )
    write_csv(
        out_dir / "method_win_rates_constrained.csv",
        constrained_rank_rows,
        ["method", "wins", "total_feasible_conditions", "win_rate"],
    )
    write_csv(
        out_dir / "avg_improvement_vs_hash.csv",
        avg_impr_rows,
        [
            "method",
            "n",
            "avg_cost_reduction_vs_hash_pct",
            "avg_remote_ratio_reduction_vs_hash_pct",
            "avg_imbalance",
        ],
    )

    print(f"Wrote: {out_dir / 'best_method_by_condition.csv'}")
    print(f"Wrote: {out_dir / 'best_feasible_method_by_condition.csv'}")
    print(f"Wrote: {out_dir / 'method_win_rates.csv'}")
    print(f"Wrote: {out_dir / 'method_win_rates_constrained.csv'}")
    print(f"Wrote: {out_dir / 'avg_improvement_vs_hash.csv'}")


if __name__ == "__main__":
    main()
