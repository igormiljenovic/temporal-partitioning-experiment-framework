from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: List[Dict[str, str]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def f(row: Dict[str, str], key: str) -> float:
    return float(row[key])


def i(row: Dict[str, str], key: str) -> int:
    return int(float(row[key]))


def collapse_best_lambda_per_method(rows: List[Dict[str, str]], remote_cost: float) -> List[Dict[str, str]]:
    grouped: Dict[Tuple[str, str, int, str], List[Dict[str, str]]] = defaultdict(list)
    for row in rows:
        if f(row, "remote_cost") != remote_cost:
            continue
        grouped[(row["dataset"], row["workload"], i(row, "k"), row["method"])].append(row)

    out: List[Dict[str, str]] = []
    for _, candidates in grouped.items():
        out.append(min(candidates, key=lambda r: f(r, "avg_query_cost_mean")))
    return out


def fmt_float(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def fmt_pct(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}"


def sort_workloads(names: Iterable[str]) -> List[str]:
    order = {"recent": 0, "mixed": 1, "historical": 2}
    return sorted(names, key=lambda n: (order.get(n, 99), n))


def build_condition_map(aggregated: List[Dict[str, str]], remote_cost: float) -> Dict[Tuple[str, str, int, str], Dict[str, str]]:
    selected = collapse_best_lambda_per_method(aggregated, remote_cost)
    out: Dict[Tuple[str, str, int, str], Dict[str, str]] = {}
    for r in selected:
        out[(r["dataset"], r["workload"], i(r, "k"), r["method"])] = r
    return out


def build_table_experiment_setup(config: Dict[str, object]) -> List[Dict[str, str]]:
    datasets = config["datasets"]
    ds_bits = []
    for ds in datasets:
        if ds["type"] == "synthetic_community":
            ds_bits.append(
                f"{ds['name']}: community/hotspot, nodes={ds['num_nodes']}, edges={ds['num_edges']}, communities={ds['num_communities']}, max_time={ds['max_time']}"
            )
        elif ds["type"] == "synthetic_temporal_drift":
            ds_bits.append(
                f"{ds['name']}: temporal drift, nodes={ds['num_nodes']}, edges={ds['num_edges']}, communities={ds['num_communities']}, phases={ds['num_phases']}, max_time={ds['max_time']}"
            )
        else:
            ds_bits.append(
                f"{ds['name']}: {ds['type']}, nodes={ds['num_nodes']}, edges={ds['num_edges']}, max_time={ds['max_time']}"
            )

    rows = [
        {"Component": "Seeds", "Setting": str(config["global"]["num_seeds"])},
        {"Component": "Queries per workload", "Setting": str(config["global"]["query_count"])},
        {
            "Component": "Cost model",
            "Setting": f"local_cost={config['global']['local_cost']}, remote_costs={config['global']['remote_costs']}",
        },
        {"Component": "Partition counts", "Setting": str(config["partition_counts"])},
        {"Component": "Partition methods", "Setting": ", ".join(config["partitioners"])},
        {"Component": "Temporal lambda values", "Setting": str(config["temporal_params"]["lambda_values"])},
        {"Component": "Balance tolerance", "Setting": str(config["temporal_params"]["balance_tolerance"])},
        {"Component": "Workloads", "Setting": ", ".join(w["name"] for w in config["workloads"])},
        {"Component": "Datasets", "Setting": " ; ".join(ds_bits)},
    ]
    return rows


def build_table_method_summary(
    unconstrained: List[Dict[str, str]],
    constrained: List[Dict[str, str]],
    improvement: List[Dict[str, str]],
) -> List[Dict[str, str]]:
    unc_map = {r["method"]: r for r in unconstrained}
    con_map = {r["method"]: r for r in constrained}
    imp_map = {r["method"]: r for r in improvement}
    methods = sorted(set(unc_map) | set(con_map) | set(imp_map))

    rows = []
    for method in methods:
        unc = unc_map.get(method)
        con = con_map.get(method)
        imp = imp_map.get(method)
        rows.append(
            {
                "method": method,
                "unconstrained_win_rate_pct": fmt_pct(100.0 * float(unc["win_rate"])) if unc else "",
                "feasible_win_rate_pct": fmt_pct(100.0 * float(con["win_rate"])) if con else "",
                "avg_cost_reduction_vs_hash_pct": fmt_pct(float(imp["avg_cost_reduction_vs_hash_pct"])) if imp else "",
                "avg_remote_ratio_reduction_vs_hash_pct": fmt_pct(float(imp["avg_remote_ratio_reduction_vs_hash_pct"])) if imp else "",
                "avg_imbalance": fmt_float(float(imp["avg_imbalance"])) if imp else "",
            }
        )
    return rows


def build_table_best_feasible(best_feasible_rows: List[Dict[str, str]], dataset: str) -> List[Dict[str, str]]:
    rows = [r for r in best_feasible_rows if r["dataset"] == dataset]
    out: List[Dict[str, str]] = []
    for r in sorted(rows, key=lambda x: (x["workload"], int(x["k"]))):
        out.append(
            {
                "workload": r["workload"],
                "k": r["k"],
                "best_method": r["best_feasible_method"],
                "best_lambda": r["best_feasible_lambda"],
                "avg_query_cost": fmt_float(float(r["best_feasible_avg_query_cost"])),
                "remote_ratio": fmt_float(float(r["best_feasible_remote_ratio"])),
                "imbalance": fmt_float(float(r["best_feasible_imbalance"])),
            }
        )
    return out


def build_table_structure_vs_temporal_summary(aggregated: List[Dict[str, str]], remote_cost: float) -> List[Dict[str, str]]:
    cond_map = build_condition_map(aggregated, remote_cost)
    datasets = sorted({k[0] for k in cond_map.keys()})
    workloads = sort_workloads({k[1] for k in cond_map.keys()})
    ks = sorted({k[2] for k in cond_map.keys()})

    rows: List[Dict[str, str]] = []
    overall_deltas: List[float] = []
    overall_better = 0
    overall_total = 0

    for ds in datasets:
        deltas: List[float] = []
        better = 0
        total = 0
        for wl in workloads:
            for k in ks:
                key_s = (ds, wl, k, "structure_greedy")
                key_t = (ds, wl, k, "temporal_aware")
                if key_s not in cond_map or key_t not in cond_map:
                    continue
                s = f(cond_map[key_s], "avg_query_cost_mean")
                t = f(cond_map[key_t], "avg_query_cost_mean")
                if s <= 0:
                    continue
                delta = (t - s) / s * 100.0
                deltas.append(delta)
                total += 1
                if t < s:
                    better += 1

        if not deltas:
            continue

        rows.append(
            {
                "scope": ds,
                "temporal_better_conditions": f"{better}/{total}",
                "avg_temporal_minus_structure_pct": fmt_pct(sum(deltas) / len(deltas)),
                "best_temporal_advantage_pct": fmt_pct(min(deltas)),
                "worst_temporal_gap_pct": fmt_pct(max(deltas)),
            }
        )
        overall_deltas.extend(deltas)
        overall_better += better
        overall_total += total

    if overall_deltas:
        rows.append(
            {
                "scope": "overall",
                "temporal_better_conditions": f"{overall_better}/{overall_total}",
                "avg_temporal_minus_structure_pct": fmt_pct(sum(overall_deltas) / len(overall_deltas)),
                "best_temporal_advantage_pct": fmt_pct(min(overall_deltas)),
                "worst_temporal_gap_pct": fmt_pct(max(overall_deltas)),
            }
        )
    return rows


def build_table_workload_effect_summary(
    aggregated: List[Dict[str, str]],
    best_feasible_rows: List[Dict[str, str]],
    remote_cost: float,
) -> List[Dict[str, str]]:
    cond_map = build_condition_map(aggregated, remote_cost)
    datasets = sorted({k[0] for k in cond_map.keys()})
    workloads = sort_workloads({k[1] for k in cond_map.keys()})
    ks = sorted({k[2] for k in cond_map.keys()})

    rows: List[Dict[str, str]] = []
    for wl in workloads:
        deltas_hash: List[float] = []
        deltas_struct: List[float] = []
        deltas_remote_ratio_hash: List[float] = []
        conditions = 0

        for ds in datasets:
            for k in ks:
                key_h = (ds, wl, k, "hash")
                key_s = (ds, wl, k, "structure_greedy")
                key_t = (ds, wl, k, "temporal_aware")
                if key_h not in cond_map or key_s not in cond_map or key_t not in cond_map:
                    continue

                h_cost = f(cond_map[key_h], "avg_query_cost_mean")
                s_cost = f(cond_map[key_s], "avg_query_cost_mean")
                t_cost = f(cond_map[key_t], "avg_query_cost_mean")
                h_rr = f(cond_map[key_h], "remote_ratio_mean")
                t_rr = f(cond_map[key_t], "remote_ratio_mean")

                if h_cost > 0:
                    deltas_hash.append((h_cost - t_cost) / h_cost * 100.0)
                if s_cost > 0:
                    deltas_struct.append((s_cost - t_cost) / s_cost * 100.0)
                if h_rr > 0:
                    deltas_remote_ratio_hash.append((h_rr - t_rr) / h_rr * 100.0)
                conditions += 1

        win_counts: Dict[str, int] = defaultdict(int)
        for r in best_feasible_rows:
            if r["workload"] == wl:
                win_counts[r["best_feasible_method"]] += 1

        temporal_wins = win_counts.get("temporal_aware", 0)
        structure_wins = win_counts.get("structure_greedy", 0)
        hash_wins = win_counts.get("hash", 0)

        rows.append(
            {
                "workload": wl,
                "temporal_wins": f"{temporal_wins}/{conditions if conditions else 0}",
                "structure_wins": str(structure_wins),
                "hash_wins": str(hash_wins),
                "avg_temporal_vs_hash_cost_reduction_pct": fmt_pct(sum(deltas_hash) / len(deltas_hash) if deltas_hash else 0.0),
                "avg_temporal_vs_structure_delta_pct": fmt_pct(sum(deltas_struct) / len(deltas_struct) if deltas_struct else 0.0),
                "avg_temporal_vs_hash_remote_ratio_reduction_pct": fmt_pct(
                    sum(deltas_remote_ratio_hash) / len(deltas_remote_ratio_hash) if deltas_remote_ratio_hash else 0.0
                ),
            }
        )
    return rows


def build_table_partition_count_summary(
    aggregated: List[Dict[str, str]],
    best_feasible_rows: List[Dict[str, str]],
    remote_cost: float,
) -> List[Dict[str, str]]:
    cond_map = build_condition_map(aggregated, remote_cost)
    datasets = sorted({k[0] for k in cond_map.keys()})
    workloads = sort_workloads({k[1] for k in cond_map.keys()})
    ks = sorted({k[2] for k in cond_map.keys()})

    rows: List[Dict[str, str]] = []
    for k in ks:
        deltas_hash_all: List[float] = []
        deltas_hash_recent: List[float] = []
        deltas_struct_recent: List[float] = []
        conditions = 0

        for ds in datasets:
            for wl in workloads:
                key_h = (ds, wl, k, "hash")
                key_s = (ds, wl, k, "structure_greedy")
                key_t = (ds, wl, k, "temporal_aware")
                if key_h not in cond_map or key_s not in cond_map or key_t not in cond_map:
                    continue

                h_cost = f(cond_map[key_h], "avg_query_cost_mean")
                s_cost = f(cond_map[key_s], "avg_query_cost_mean")
                t_cost = f(cond_map[key_t], "avg_query_cost_mean")
                if h_cost > 0:
                    deltas_hash_all.append((h_cost - t_cost) / h_cost * 100.0)
                if wl == "recent" and h_cost > 0:
                    deltas_hash_recent.append((h_cost - t_cost) / h_cost * 100.0)
                if wl == "recent" and s_cost > 0:
                    deltas_struct_recent.append((s_cost - t_cost) / s_cost * 100.0)
                conditions += 1

        temporal_wins = sum(
            1
            for r in best_feasible_rows
            if int(r["k"]) == k and r["best_feasible_method"] == "temporal_aware"
        )

        rows.append(
            {
                "k": str(k),
                "temporal_wins": f"{temporal_wins}/{conditions if conditions else 0}",
                "avg_temporal_vs_hash_cost_reduction_pct": fmt_pct(sum(deltas_hash_all) / len(deltas_hash_all) if deltas_hash_all else 0.0),
                "avg_temporal_vs_hash_recent_pct": fmt_pct(sum(deltas_hash_recent) / len(deltas_hash_recent) if deltas_hash_recent else 0.0),
                "avg_temporal_vs_structure_recent_pct": fmt_pct(
                    sum(deltas_struct_recent) / len(deltas_struct_recent) if deltas_struct_recent else 0.0
                ),
            }
        )
    return rows


def build_table_ablation_impact_summary(
    aggregated: List[Dict[str, str]],
    remote_cost: float,
    max_imbalance: float,
) -> List[Dict[str, str]]:
    cond_map = build_condition_map(aggregated, remote_cost)
    datasets = sorted({k[0] for k in cond_map.keys()})
    workloads = sort_workloads({k[1] for k in cond_map.keys()})
    ks = sorted({k[2] for k in cond_map.keys()})

    ablations = [
        ("temporal_no_recency", "remove recency"),
        ("temporal_no_activity_order", "remove activity order"),
        ("temporal_no_balance", "remove balance"),
    ]

    out: List[Dict[str, str]] = []
    for method, tag in ablations:
        entries: List[Tuple[float, str, float, float]] = []
        raw_rows: List[Dict[str, str]] = []
        for ds in datasets:
            for wl in workloads:
                for k in ks:
                    key_t = (ds, wl, k, "temporal_aware")
                    key_a = (ds, wl, k, method)
                    if key_t not in cond_map or key_a not in cond_map:
                        continue
                    t_cost = f(cond_map[key_t], "avg_query_cost_mean")
                    a_cost = f(cond_map[key_a], "avg_query_cost_mean")
                    delta = ((a_cost - t_cost) / t_cost * 100.0) if t_cost > 0 else 0.0
                    scenario = f"{ds}|{wl}|k={k}"
                    entries.append((delta, scenario, t_cost, a_cost))
                    raw_rows.append(cond_map[key_a])

        if not entries:
            continue

        mean_delta = sum(d for d, _, _, _ in entries) / len(entries)
        better_count = sum(1 for d, _, _, _ in entries if d < 0)
        worse_count = sum(1 for d, _, _, _ in entries if d > 0)
        equal_count = sum(1 for d, _, _, _ in entries if abs(d) < 1e-9)

        max_worse = max(entries, key=lambda x: x[0])
        max_better = min(entries, key=lambda x: x[0])

        avg_imb = sum(f(r, "partition_imbalance_mean") for r in raw_rows) / len(raw_rows)
        feasible_count = sum(1 for r in raw_rows if f(r, "partition_imbalance_mean") <= max_imbalance)

        out.append(
            {
                "ablation": method,
                "change": tag,
                "mean_delta_vs_temporal_pct": fmt_pct(mean_delta),
                "better_worse_equal": f"{better_count}/{worse_count}/{equal_count}",
                "max_worse_delta_pct": fmt_pct(max_worse[0]),
                "max_worse_scenario": max_worse[1],
                "max_better_delta_pct": fmt_pct(max_better[0]),
                "max_better_scenario": max_better[1],
                "avg_imbalance": fmt_float(avg_imb),
                "feasible_conditions": f"{feasible_count}/{len(raw_rows)}",
            }
        )
    return out


def build_table_runtime_overhead_summary(aggregated: List[Dict[str, str]], remote_cost: float) -> List[Dict[str, str]]:
    selected = collapse_best_lambda_per_method(aggregated, remote_cost)
    grouped: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for r in selected:
        grouped[r["method"]].append(r)

    hash_avg = 1.0
    if "hash" in grouped:
        hash_avg = sum(f(r, "partition_runtime_sec_mean") for r in grouped["hash"]) / len(grouped["hash"])

    rows: List[Dict[str, str]] = []
    for method in sorted(grouped.keys()):
        vals = [f(r, "partition_runtime_sec_mean") for r in grouped[method]]
        avg_val = sum(vals) / len(vals)
        rows.append(
            {
                "method": method,
                "avg_partition_runtime_sec": f"{avg_val:.6f}",
                "avg_partition_runtime_ms": f"{avg_val * 1000.0:.3f}",
                "min_partition_runtime_sec": f"{min(vals):.6f}",
                "max_partition_runtime_sec": f"{max(vals):.6f}",
                "runtime_vs_hash_x": f"{(avg_val / hash_avg) if hash_avg > 0 else 0.0:.1f}",
            }
        )
    return rows


def build_table_feasibility_coverage_summary(
    aggregated: List[Dict[str, str]],
    remote_cost: float,
    max_imbalance: float,
) -> List[Dict[str, str]]:
    selected = collapse_best_lambda_per_method(aggregated, remote_cost)
    grouped: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for r in selected:
        grouped[r["method"]].append(r)

    rows: List[Dict[str, str]] = []
    for method in sorted(grouped.keys()):
        vals = grouped[method]
        total = len(vals)
        feasible = [r for r in vals if f(r, "partition_imbalance_mean") <= max_imbalance]
        avg_imb = sum(f(r, "partition_imbalance_mean") for r in vals) / total
        rows.append(
            {
                "method": method,
                "feasible_conditions": f"{len(feasible)}/{total}",
                "feasible_rate_pct": fmt_pct(100.0 * len(feasible) / total if total else 0.0),
                "avg_imbalance": fmt_float(avg_imb),
            }
        )
    return rows


def find_row(
    aggregated: List[Dict[str, str]],
    dataset: str,
    workload: str,
    k: int,
    method: str,
    remote_cost: float,
    lambda_decay: float,
) -> Dict[str, str] | None:
    for r in aggregated:
        if (
            r["dataset"] == dataset
            and r["workload"] == workload
            and i(r, "k") == k
            and r["method"] == method
            and abs(f(r, "remote_cost") - remote_cost) < 1e-9
            and abs(f(r, "lambda_decay") - lambda_decay) < 1e-9
        ):
            return r
    return None


def build_table_representative(aggregated: List[Dict[str, str]], remote_cost: float) -> List[Dict[str, str]]:
    scenarios = [
        ("community_hotspot", "recent", 8, "hash", 0.0),
        ("community_hotspot", "recent", 8, "structure_greedy", 0.0),
        ("community_hotspot", "recent", 8, "temporal_aware", 0.10),
        ("community_hotspot", "mixed", 8, "hash", 0.0),
        ("community_hotspot", "mixed", 8, "structure_greedy", 0.0),
        ("community_hotspot", "mixed", 8, "temporal_aware", 0.10),
        ("temporal_drift", "recent", 8, "hash", 0.0),
        ("temporal_drift", "recent", 8, "structure_greedy", 0.0),
        ("temporal_drift", "recent", 8, "temporal_aware", 0.05),
        ("temporal_drift", "historical", 8, "hash", 0.0),
        ("temporal_drift", "historical", 8, "structure_greedy", 0.0),
        ("temporal_drift", "historical", 8, "temporal_aware", 0.10),
    ]
    rows = []
    for ds, wl, k, method, lam in scenarios:
        row = find_row(aggregated, ds, wl, k, method, remote_cost, lam)
        if not row:
            continue
        rows.append(
            {
                "dataset": ds,
                "workload": wl,
                "k": str(k),
                "method": method,
                "lambda": fmt_float(f(row, "lambda_decay"), 2),
                "avg_query_cost_mean": fmt_float(f(row, "avg_query_cost_mean")),
                "avg_query_cost_ci95": fmt_float(f(row, "avg_query_cost_ci95")),
                "remote_ratio_mean": fmt_float(f(row, "remote_ratio_mean"), 4),
                "remote_ratio_ci95": fmt_float(f(row, "remote_ratio_ci95"), 4),
            }
        )
    return rows


def build_table_lambda_sweep(aggregated: List[Dict[str, str]], remote_cost: float) -> List[Dict[str, str]]:
    rows = []
    for r in aggregated:
        if (
            r["dataset"] == "temporal_drift"
            and r["workload"] == "recent"
            and i(r, "k") == 8
            and r["method"] == "temporal_aware"
            and abs(f(r, "remote_cost") - remote_cost) < 1e-9
        ):
            rows.append(
                {
                    "lambda": fmt_float(f(r, "lambda_decay"), 2),
                    "avg_query_cost_mean": fmt_float(f(r, "avg_query_cost_mean")),
                    "avg_query_cost_ci95": fmt_float(f(r, "avg_query_cost_ci95")),
                    "remote_ratio_mean": fmt_float(f(r, "remote_ratio_mean"), 4),
                    "remote_ratio_ci95": fmt_float(f(r, "remote_ratio_ci95"), 4),
                    "partition_imbalance_mean": fmt_float(f(r, "partition_imbalance_mean")),
                }
            )
    return sorted(rows, key=lambda r: float(r["lambda"]))


def build_table_metric_catalog() -> List[Dict[str, str]]:
    return [
        {
            "metric": "avg_local_accesses",
            "definition": "Mean number of local edge accesses per query.",
            "chapter_use": "Chapter 5 (locality analysis)",
        },
        {
            "metric": "avg_remote_accesses",
            "definition": "Mean number of remote edge accesses per query.",
            "chapter_use": "Chapter 5 (communication overhead)",
        },
        {
            "metric": "remote_ratio",
            "definition": "Remote accesses divided by total accesses.",
            "chapter_use": "Chapter 3 and Chapter 5",
        },
        {
            "metric": "locality_ratio",
            "definition": "Local accesses divided by total accesses.",
            "chapter_use": "Chapter 5",
        },
        {
            "metric": "avg_query_cost",
            "definition": "Weighted query cost using local_cost and remote_cost.",
            "chapter_use": "Primary metric in Chapter 5",
        },
        {
            "metric": "partition_imbalance",
            "definition": "Largest partition size divided by average partition size.",
            "chapter_use": "Chapter 4 and Chapter 5 feasibility",
        },
        {
            "metric": "partition_runtime_sec",
            "definition": "Partitioning preprocessing runtime in seconds.",
            "chapter_use": "Chapter 5 overhead discussion",
        },
    ]


def build_table_workload_catalog(config: Dict[str, object]) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for w in config["workloads"]:
        name = w["name"]
        if name == "recent":
            desc = "End time sampled near timeline end; short windows."
        elif name == "mixed":
            desc = "End time across full timeline; mixed window sizes."
        elif name == "historical":
            desc = "End time in later timeline; broad windows covering long history."
        else:
            desc = "Configured profile."
        rows.append(
            {
                "workload": name,
                "profile": w["profile"],
                "seed_offset": str(w["seed_offset"]),
                "description": desc,
            }
        )
    return rows


def build_table_partitioner_catalog() -> List[Dict[str, str]]:
    return [
        {"method": "hash", "type": "baseline", "notes": "Deterministic modulo assignment; perfectly balanced."},
        {"method": "random", "type": "baseline", "notes": "Random assignment control baseline."},
        {"method": "structure_greedy", "type": "strong static baseline", "notes": "Greedy affinity without temporal recency."},
        {"method": "temporal_aware", "type": "proposed", "notes": "Greedy affinity with exponential temporal decay."},
        {"method": "temporal_no_recency", "type": "ablation", "notes": "Temporal method without recency term."},
        {"method": "temporal_no_activity_order", "type": "ablation", "notes": "Temporal method without activity-based ordering."},
        {"method": "temporal_no_balance", "type": "ablation", "notes": "Temporal method without balance constraint."},
    ]


def draw_pipeline_overview_svg(out_path: Path) -> None:
    width, height = 1080, 320
    lines = svg_header(width, height)
    lines.append('<text class="title" x="540" y="30" text-anchor="middle">Experimental Pipeline Overview</text>')

    boxes = [
        (40, 110, 180, 80, "Dataset\nGeneration"),
        (250, 110, 180, 80, "Partitioning\nMethod"),
        (460, 110, 180, 80, "Workload\nGeneration"),
        (670, 110, 180, 80, "Query\nSimulation"),
        (880, 110, 160, 80, "Aggregation\n& Reporting"),
    ]
    for x, y, w, h, label in boxes:
        lines.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="#f7f7f7" stroke="#333" rx="8"/>')
        for idx, part in enumerate(label.split("\\n")):
            lines.append(f'<text x="{x + w/2}" y="{y + 35 + idx*18}" text-anchor="middle">{part}</text>')

    for x1, y1, x2, y2 in [(220, 150, 250, 150), (430, 150, 460, 150), (640, 150, 670, 150), (850, 150, 880, 150)]:
        lines.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#333" stroke-width="2"/>')
        lines.append(f'<polygon points="{x2},{y2} {x2-8},{y2-5} {x2-8},{y2+5}" fill="#333"/>')

    lines.append('<text x="540" y="260" text-anchor="middle">Repeated over datasets × workloads × k × methods × lambda × seeds × cost ratios</text>')
    write_svg(out_path, lines)


def grouped_average_best_lambda(
    aggregated: List[Dict[str, str]],
    remote_cost: float,
    max_imbalance: float,
    methods: Iterable[str],
) -> Dict[Tuple[str, str, str], Tuple[float, float]]:
    selected = collapse_best_lambda_per_method(aggregated, remote_cost)
    grouped: Dict[Tuple[str, str, str], List[Dict[str, str]]] = defaultdict(list)
    for r in selected:
        if r["method"] not in methods:
            continue
        if f(r, "partition_imbalance_mean") > max_imbalance:
            continue
        grouped[(r["dataset"], r["workload"], r["method"])].append(r)

    out: Dict[Tuple[str, str, str], Tuple[float, float]] = {}
    for key, rows in grouped.items():
        mean_cost = sum(f(r, "avg_query_cost_mean") for r in rows) / len(rows)
        mean_remote = sum(f(r, "remote_ratio_mean") for r in rows) / len(rows)
        out[key] = (mean_cost, mean_remote)
    return out


def metric_range(values: Iterable[float], pad: float = 0.10) -> Tuple[float, float]:
    values_list = list(values)
    vmin = min(values_list)
    vmax = max(values_list)
    if math.isclose(vmin, vmax):
        return vmin - 1.0, vmax + 1.0
    span = vmax - vmin
    return vmin - span * pad, vmax + span * pad


def svg_header(width: int, height: int) -> List[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:Arial,Helvetica,sans-serif;font-size:12px;} .title{font-size:16px;font-weight:bold;} .axis{stroke:#222;stroke-width:1;} .grid{stroke:#ddd;stroke-width:1;} .legend{font-size:11px;} </style>',
    ]


def svg_footer() -> str:
    return "</svg>"


def write_svg(path: Path, lines: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines + [svg_footer()]), encoding="utf-8")


def color_for_method(method: str) -> str:
    cmap = {
        "hash": "#4E79A7",
        "structure_greedy": "#59A14F",
        "temporal_aware": "#E15759",
        "temporal_no_activity_order": "#F28E2B",
        "random": "#B07AA1",
        "temporal_no_balance": "#9C755F",
        "temporal_no_recency": "#76B7B2",
    }
    return cmap.get(method, "#555")


def draw_grouped_bar_cost_by_workload(
    aggregated: List[Dict[str, str]],
    out_path: Path,
    remote_cost: float,
    max_imbalance: float,
) -> None:
    methods = ["hash", "structure_greedy", "temporal_aware", "temporal_no_activity_order"]
    data = grouped_average_best_lambda(aggregated, remote_cost, max_imbalance, methods)
    datasets = sorted({k[0] for k in data.keys()})
    workloads = ["recent", "mixed", "historical"]

    width, height = 1280, 760
    margin_left, margin_right, margin_top, margin_bottom = 80, 40, 70, 80
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom

    values = [v[0] for v in data.values()]
    y_min, y_max = metric_range(values, pad=0.05)

    lines = svg_header(width, height)
    lines.append(f'<text class="title" x="{width/2}" y="30" text-anchor="middle">Avg Query Cost by Dataset, Workload, and Method (feasible)</text>')

    lines.append(f'<line class="axis" x1="{margin_left}" y1="{margin_top+plot_h}" x2="{margin_left+plot_w}" y2="{margin_top+plot_h}"/>')
    lines.append(f'<line class="axis" x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top+plot_h}"/>')

    ticks = 6
    for t in range(ticks + 1):
        frac = t / ticks
        y = margin_top + plot_h * (1 - frac)
        val = y_min + (y_max - y_min) * frac
        lines.append(f'<line class="grid" x1="{margin_left}" y1="{y:.2f}" x2="{margin_left+plot_w}" y2="{y:.2f}"/>')
        lines.append(f'<text x="{margin_left-8}" y="{y+4:.2f}" text-anchor="end">{val:.0f}</text>')

    n_groups = len(datasets) * len(workloads)
    group_gap = 18
    group_w = (plot_w - group_gap * (n_groups - 1)) / n_groups
    bar_w = group_w / (len(methods) + 1)

    idx = 0
    for ds in datasets:
        for wl in workloads:
            gx = margin_left + idx * (group_w + group_gap)
            for m_idx, method in enumerate(methods):
                key = (ds, wl, method)
                if key not in data:
                    continue
                cost, _ = data[key]
                y = margin_top + plot_h * (1 - (cost - y_min) / (y_max - y_min))
                h = margin_top + plot_h - y
                x = gx + (m_idx + 0.5) * bar_w
                lines.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_w*0.85:.2f}" height="{h:.2f}" fill="{color_for_method(method)}"/>')

            label = f"{ds}\n{wl}"
            lines.append(f'<text x="{gx + group_w/2:.2f}" y="{margin_top+plot_h+18}" text-anchor="middle">{wl}</text>')
            lines.append(f'<text x="{gx + group_w/2:.2f}" y="{margin_top+plot_h+34}" text-anchor="middle" class="legend">{ds}</text>')
            idx += 1

    legend_x, legend_y = width - 300, 90
    for li, method in enumerate(methods):
        y = legend_y + li * 20
        lines.append(f'<rect x="{legend_x}" y="{y-10}" width="12" height="12" fill="{color_for_method(method)}"/>')
        lines.append(f'<text x="{legend_x+18}" y="{y}" class="legend">{method}</text>')

    lines.append(f'<text x="{margin_left+plot_w/2}" y="{height-20}" text-anchor="middle">Workload (grouped by dataset)</text>')
    lines.append(f'<text x="20" y="{margin_top+plot_h/2}" transform="rotate(-90,20,{margin_top+plot_h/2})" text-anchor="middle">Average Query Cost</text>')
    write_svg(out_path, lines)


def draw_scatter_tradeoff(
    aggregated: List[Dict[str, str]],
    out_path: Path,
    remote_cost: float,
    max_imbalance: float,
) -> None:
    selected = collapse_best_lambda_per_method(aggregated, remote_cost)
    grouped: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for r in selected:
        if f(r, "partition_imbalance_mean") <= max_imbalance:
            grouped[r["method"]].append(r)

    summary = []
    for method, rows in grouped.items():
        summary.append(
            {
                "method": method,
                "cost": sum(f(r, "avg_query_cost_mean") for r in rows) / len(rows),
                "imb": sum(f(r, "partition_imbalance_mean") for r in rows) / len(rows),
                "rr": sum(f(r, "remote_ratio_mean") for r in rows) / len(rows),
            }
        )

    width, height = 980, 640
    margin_left, margin_right, margin_top, margin_bottom = 80, 40, 70, 80
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom

    x_min, x_max = metric_range([s["imb"] for s in summary], pad=0.15)
    y_min, y_max = metric_range([s["cost"] for s in summary], pad=0.15)

    lines = svg_header(width, height)
    lines.append(f'<text class="title" x="{width/2}" y="30" text-anchor="middle">Trade-off: Cost vs Imbalance (feasible methods)</text>')
    lines.append(f'<line class="axis" x1="{margin_left}" y1="{margin_top+plot_h}" x2="{margin_left+plot_w}" y2="{margin_top+plot_h}"/>')
    lines.append(f'<line class="axis" x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top+plot_h}"/>')

    for t in range(6):
        frac = t / 5
        x = margin_left + plot_w * frac
        y = margin_top + plot_h * (1 - frac)
        xv = x_min + (x_max - x_min) * frac
        yv = y_min + (y_max - y_min) * frac
        lines.append(f'<line class="grid" x1="{x:.2f}" y1="{margin_top}" x2="{x:.2f}" y2="{margin_top+plot_h}"/>')
        lines.append(f'<line class="grid" x1="{margin_left}" y1="{y:.2f}" x2="{margin_left+plot_w}" y2="{y:.2f}"/>')
        lines.append(f'<text x="{x:.2f}" y="{margin_top+plot_h+18}" text-anchor="middle">{xv:.2f}</text>')
        lines.append(f'<text x="{margin_left-8}" y="{y+4:.2f}" text-anchor="end">{yv:.0f}</text>')

    for s in summary:
        x = margin_left + (s["imb"] - x_min) / (x_max - x_min) * plot_w
        y = margin_top + (1 - (s["cost"] - y_min) / (y_max - y_min)) * plot_h
        r = 7
        lines.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color_for_method(s["method"])}"/>')
        lines.append(f'<text x="{x+10:.2f}" y="{y-8:.2f}" class="legend">{s["method"]}</text>')

    lines.append(f'<text x="{margin_left+plot_w/2}" y="{height-20}" text-anchor="middle">Average Imbalance</text>')
    lines.append(f'<text x="20" y="{margin_top+plot_h/2}" transform="rotate(-90,20,{margin_top+plot_h/2})" text-anchor="middle">Average Query Cost</text>')
    write_svg(out_path, lines)


def draw_line_lambda_sensitivity(aggregated: List[Dict[str, str]], out_path: Path, remote_cost: float) -> None:
    rows = []
    for r in aggregated:
        if (
            r["dataset"] == "temporal_drift"
            and r["workload"] == "recent"
            and i(r, "k") == 8
            and r["method"] == "temporal_aware"
            and abs(f(r, "remote_cost") - remote_cost) < 1e-9
        ):
            rows.append(r)

    if not rows:
        return
    rows = sorted(rows, key=lambda r: f(r, "lambda_decay"))
    xs = [f(r, "lambda_decay") for r in rows]
    ys = [f(r, "avg_query_cost_mean") for r in rows]

    width, height = 940, 620
    margin_left, margin_right, margin_top, margin_bottom = 90, 40, 70, 80
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom
    x_min, x_max = metric_range(xs, pad=0.15)
    y_min, y_max = metric_range(ys, pad=0.10)

    lines = svg_header(width, height)
    lines.append(f'<text class="title" x="{width/2}" y="30" text-anchor="middle">Lambda Sensitivity: temporal_drift recent, k=8, temporal_aware</text>')
    lines.append(f'<line class="axis" x1="{margin_left}" y1="{margin_top+plot_h}" x2="{margin_left+plot_w}" y2="{margin_top+plot_h}"/>')
    lines.append(f'<line class="axis" x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top+plot_h}"/>')

    for t in range(6):
        frac = t / 5
        x = margin_left + plot_w * frac
        y = margin_top + plot_h * (1 - frac)
        xv = x_min + (x_max - x_min) * frac
        yv = y_min + (y_max - y_min) * frac
        lines.append(f'<line class="grid" x1="{x:.2f}" y1="{margin_top}" x2="{x:.2f}" y2="{margin_top+plot_h}"/>')
        lines.append(f'<line class="grid" x1="{margin_left}" y1="{y:.2f}" x2="{margin_left+plot_w}" y2="{y:.2f}"/>')
        lines.append(f'<text x="{x:.2f}" y="{margin_top+plot_h+18}" text-anchor="middle">{xv:.3f}</text>')
        lines.append(f'<text x="{margin_left-8}" y="{y+4:.2f}" text-anchor="end">{yv:.0f}</text>')

    points = []
    for r in rows:
        x = margin_left + (f(r, "lambda_decay") - x_min) / (x_max - x_min) * plot_w
        y = margin_top + (1 - (f(r, "avg_query_cost_mean") - y_min) / (y_max - y_min)) * plot_h
        points.append((x, y, r))

    poly = " ".join(f"{x:.2f},{y:.2f}" for x, y, _ in points)
    lines.append(f'<polyline fill="none" stroke="#E15759" stroke-width="2" points="{poly}"/>')
    for x, y, r in points:
        lines.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" fill="#E15759"/>')
        lines.append(f'<text x="{x+8:.2f}" y="{y-8:.2f}" class="legend">lambda={f(r, "lambda_decay"):.2f}</text>')

    lines.append(f'<text x="{margin_left+plot_w/2}" y="{height-20}" text-anchor="middle">Lambda decay</text>')
    lines.append(f'<text x="20" y="{margin_top+plot_h/2}" transform="rotate(-90,20,{margin_top+plot_h/2})" text-anchor="middle">Average Query Cost</text>')
    write_svg(out_path, lines)


def write_table_bundle(
    out_dir: Path,
    table_name: str,
    rows: List[Dict[str, str]],
    columns: List[str],
    caption: str,
    label: str,
) -> None:
    write_csv(out_dir / f"{table_name}.csv", rows, columns)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build thesis-ready tables and charts")
    parser.add_argument("--results-dir", required=True, help="e.g. results/tuned")
    parser.add_argument("--out-dir", required=True, help="e.g. thesis_assets/tuned")
    parser.add_argument("--remote-cost", type=float, default=10.0)
    parser.add_argument("--max-imbalance", type=float, default=1.2)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)
    tables_dir = out_dir / "tables"
    figures_dir = out_dir / "figures"

    aggregated = read_csv(results_dir / "aggregated_results.csv")
    unconstrained = read_csv(results_dir / "method_win_rates.csv")
    constrained = read_csv(results_dir / "method_win_rates_constrained.csv")
    improvement = read_csv(results_dir / "avg_improvement_vs_hash.csv")
    best_feasible = read_csv(results_dir / "best_feasible_method_by_condition.csv")
    config = json.loads((results_dir / "used_config.json").read_text(encoding="utf-8"))

    table_setup = build_table_experiment_setup(config)
    write_table_bundle(
        tables_dir,
        "table_5_1_experiment_setup",
        table_setup,
        ["Component", "Setting"],
        "Final experimental setup.",
        "tab:exp_setup",
    )

    table_method = build_table_method_summary(unconstrained, constrained, improvement)
    write_table_bundle(
        tables_dir,
        "table_5_2_method_summary",
        table_method,
        [
            "method",
            "unconstrained_win_rate_pct",
            "feasible_win_rate_pct",
            "avg_cost_reduction_vs_hash_pct",
            "avg_remote_ratio_reduction_vs_hash_pct",
            "avg_imbalance",
        ],
        "Method summary under unconstrained and feasible comparisons.",
        "tab:method_summary",
    )

    write_table_bundle(
        tables_dir,
        "table_5_2a_structure_vs_temporal_summary",
        build_table_structure_vs_temporal_summary(aggregated, args.remote_cost),
        [
            "scope",
            "temporal_better_conditions",
            "avg_temporal_minus_structure_pct",
            "best_temporal_advantage_pct",
            "worst_temporal_gap_pct",
        ],
        "How often temporal_aware beats structure_greedy and by how much.",
        "tab:structure_vs_temporal",
    )

    write_table_bundle(
        tables_dir,
        "table_5_2b_workload_effect_summary",
        build_table_workload_effect_summary(aggregated, best_feasible, args.remote_cost),
        [
            "workload",
            "temporal_wins",
            "structure_wins",
            "hash_wins",
            "avg_temporal_vs_hash_cost_reduction_pct",
            "avg_temporal_vs_structure_delta_pct",
            "avg_temporal_vs_hash_remote_ratio_reduction_pct",
        ],
        "Workload-dependent behavior of temporal_aware under feasible comparison.",
        "tab:workload_effect_summary",
    )

    write_table_bundle(
        tables_dir,
        "table_5_2c_partition_count_summary",
        build_table_partition_count_summary(aggregated, best_feasible, args.remote_cost),
        [
            "k",
            "temporal_wins",
            "avg_temporal_vs_hash_cost_reduction_pct",
            "avg_temporal_vs_hash_recent_pct",
            "avg_temporal_vs_structure_recent_pct",
        ],
        "Effect of partition count on temporal_aware performance.",
        "tab:partition_count_summary",
    )

    write_table_bundle(
        tables_dir,
        "table_5_2d_ablation_impact_summary",
        build_table_ablation_impact_summary(aggregated, args.remote_cost, args.max_imbalance),
        [
            "ablation",
            "change",
            "mean_delta_vs_temporal_pct",
            "better_worse_equal",
            "max_worse_delta_pct",
            "max_worse_scenario",
            "max_better_delta_pct",
            "max_better_scenario",
            "avg_imbalance",
            "feasible_conditions",
        ],
        "Ablation impact relative to full temporal_aware method.",
        "tab:ablation_impact",
    )

    write_table_bundle(
        tables_dir,
        "table_5_2e_feasibility_coverage_summary",
        build_table_feasibility_coverage_summary(aggregated, args.remote_cost, args.max_imbalance),
        ["method", "feasible_conditions", "feasible_rate_pct", "avg_imbalance"],
        "Feasibility coverage by method under imbalance threshold.",
        "tab:feasibility_coverage",
    )

    write_table_bundle(
        tables_dir,
        "table_5_2f_runtime_overhead_summary",
        build_table_runtime_overhead_summary(aggregated, args.remote_cost),
        [
            "method",
            "avg_partition_runtime_sec",
            "avg_partition_runtime_ms",
            "min_partition_runtime_sec",
            "max_partition_runtime_sec",
            "runtime_vs_hash_x",
        ],
        "Partitioning runtime overhead by method (best-lambda collapsed).",
        "tab:runtime_overhead",
    )

    ds_names = sorted({r["dataset"] for r in best_feasible})
    for idx, ds in enumerate(ds_names, start=3):
        table_ds = build_table_best_feasible(best_feasible, ds)
        write_table_bundle(
            tables_dir,
            f"table_5_{idx}_best_feasible_{ds}",
            table_ds,
            ["workload", "k", "best_method", "best_lambda", "avg_query_cost", "remote_ratio", "imbalance"],
            f"Best feasible method by workload and k for {ds}.",
            f"tab:best_feasible_{ds}",
        )

    table_repr = build_table_representative(aggregated, args.remote_cost)
    write_table_bundle(
        tables_dir,
        "table_5_representative_scenarios",
        table_repr,
        [
            "dataset",
            "workload",
            "k",
            "method",
            "lambda",
            "avg_query_cost_mean",
            "avg_query_cost_ci95",
            "remote_ratio_mean",
            "remote_ratio_ci95",
        ],
        "Representative scenario-level comparisons with confidence intervals.",
        "tab:representative",
    )

    write_table_bundle(
        tables_dir,
        "table_3_metric_catalog",
        build_table_metric_catalog(),
        ["metric", "definition", "chapter_use"],
        "Metric definitions and chapter usage.",
        "tab:metric_catalog",
    )

    write_table_bundle(
        tables_dir,
        "table_4_workload_catalog",
        build_table_workload_catalog(config),
        ["workload", "profile", "seed_offset", "description"],
        "Workload design and intent.",
        "tab:workload_catalog",
    )

    write_table_bundle(
        tables_dir,
        "table_4_partitioner_catalog",
        build_table_partitioner_catalog(),
        ["method", "type", "notes"],
        "Partitioning methods and ablation roles.",
        "tab:partitioner_catalog",
    )

    table_lambda = build_table_lambda_sweep(aggregated, args.remote_cost)
    write_table_bundle(
        tables_dir,
        "table_appendix_lambda_sweep_temporal_drift_recent_k8",
        table_lambda,
        [
            "lambda",
            "avg_query_cost_mean",
            "avg_query_cost_ci95",
            "remote_ratio_mean",
            "remote_ratio_ci95",
            "partition_imbalance_mean",
        ],
        "Lambda sensitivity for temporal_aware on temporal_drift recent workload at k=8.",
        "tab:lambda_sweep",
    )

    draw_grouped_bar_cost_by_workload(
        aggregated=aggregated,
        out_path=figures_dir / "fig_5_1_cost_by_workload.svg",
        remote_cost=args.remote_cost,
        max_imbalance=args.max_imbalance,
    )
    draw_scatter_tradeoff(
        aggregated=aggregated,
        out_path=figures_dir / "fig_5_2_tradeoff_cost_imbalance.svg",
        remote_cost=args.remote_cost,
        max_imbalance=args.max_imbalance,
    )
    draw_line_lambda_sensitivity(
        aggregated=aggregated,
        out_path=figures_dir / "fig_5_3_lambda_sensitivity.svg",
        remote_cost=args.remote_cost,
    )
    draw_pipeline_overview_svg(figures_dir / "fig_4_pipeline_overview.svg")

    manifest_rows = [
        {"artifact": "table_5_1_experiment_setup", "purpose": "Chapter 5 setup table", "path": str(tables_dir / "table_5_1_experiment_setup.csv")},
        {"artifact": "table_5_2_method_summary", "purpose": "Method-level summary", "path": str(tables_dir / "table_5_2_method_summary.csv")},
        {
            "artifact": "table_5_2a_structure_vs_temporal_summary",
            "purpose": "Temporal-aware vs structure-aware comparison",
            "path": str(tables_dir / "table_5_2a_structure_vs_temporal_summary.csv"),
        },
        {
            "artifact": "table_5_2b_workload_effect_summary",
            "purpose": "Workload-level win and effect summary",
            "path": str(tables_dir / "table_5_2b_workload_effect_summary.csv"),
        },
        {
            "artifact": "table_5_2c_partition_count_summary",
            "purpose": "Partition-count effect summary",
            "path": str(tables_dir / "table_5_2c_partition_count_summary.csv"),
        },
        {
            "artifact": "table_5_2d_ablation_impact_summary",
            "purpose": "Ablation impact summary",
            "path": str(tables_dir / "table_5_2d_ablation_impact_summary.csv"),
        },
        {
            "artifact": "table_5_2e_feasibility_coverage_summary",
            "purpose": "Feasibility coverage by method",
            "path": str(tables_dir / "table_5_2e_feasibility_coverage_summary.csv"),
        },
        {
            "artifact": "table_5_2f_runtime_overhead_summary",
            "purpose": "Partitioning runtime overhead",
            "path": str(tables_dir / "table_5_2f_runtime_overhead_summary.csv"),
        },
        {"artifact": "table_5_representative_scenarios", "purpose": "Scenario CI comparisons", "path": str(tables_dir / "table_5_representative_scenarios.csv")},
        {"artifact": "table_appendix_lambda_sweep_temporal_drift_recent_k8", "purpose": "Appendix lambda sensitivity", "path": str(tables_dir / "table_appendix_lambda_sweep_temporal_drift_recent_k8.csv")},
        {"artifact": "table_3_metric_catalog", "purpose": "Cross-chapter metric dictionary", "path": str(tables_dir / "table_3_metric_catalog.csv")},
        {"artifact": "table_4_workload_catalog", "purpose": "Methodology workload table", "path": str(tables_dir / "table_4_workload_catalog.csv")},
        {"artifact": "table_4_partitioner_catalog", "purpose": "Methodology partitioner table", "path": str(tables_dir / "table_4_partitioner_catalog.csv")},
        {"artifact": "fig_5_1_cost_by_workload", "purpose": "Main workload comparison figure", "path": str(figures_dir / "fig_5_1_cost_by_workload.svg")},
        {"artifact": "fig_5_2_tradeoff_cost_imbalance", "purpose": "Trade-off scatter figure", "path": str(figures_dir / "fig_5_2_tradeoff_cost_imbalance.svg")},
        {"artifact": "fig_5_3_lambda_sensitivity", "purpose": "Lambda sensitivity figure", "path": str(figures_dir / "fig_5_3_lambda_sensitivity.svg")},
        {"artifact": "fig_4_pipeline_overview", "purpose": "Methodology pipeline diagram", "path": str(figures_dir / "fig_4_pipeline_overview.svg")},
    ]
    write_csv(out_dir / "artifact_manifest.csv", manifest_rows, ["artifact", "purpose", "path"])

    overview = [
        "# Thesis Assets",
        "",
        f"Source results: `{results_dir}`",
        f"Remote cost focus: `{args.remote_cost}`",
        f"Feasibility threshold: imbalance <= `{args.max_imbalance}`",
        "",
        "## Contents",
        "- `tables/`: CSV versions of thesis tables",
        "- `figures/`: SVG figures ready for thesis insertion",
        "- `artifact_manifest.csv`: quick index of generated artifacts",
    ]
    write_text(out_dir / "README.md", "\n".join(overview) + "\n")

    print(f"Generated thesis assets in: {out_dir}")


if __name__ == "__main__":
    main()
