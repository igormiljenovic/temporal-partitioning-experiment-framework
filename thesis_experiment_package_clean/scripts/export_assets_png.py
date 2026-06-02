from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
from matplotlib import patches


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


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


def render_table_png(csv_path: Path, out_path: Path) -> None:
    rows = read_csv(csv_path)
    if not rows:
        return

    cols = list(rows[0].keys())
    data = [[r[c] for c in cols] for r in rows]

    n_rows = len(data) + 1
    n_cols = len(cols)
    fig_w = max(12, min(24, 1.8 * n_cols))
    fig_h = max(3.2, min(30, 0.42 * n_rows + 1.8))

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=220)
    ax.axis("off")
    title = csv_path.stem.replace("_", " ")
    ax.set_title(title, fontsize=12, pad=12)

    table = ax.table(cellText=data, colLabels=cols, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.2)

    for (row_idx, _), cell in table.get_celld().items():
        if row_idx == 0:
            cell.set_facecolor("#e9eef6")
            cell.set_text_props(weight="bold")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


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
    return cmap.get(method, "#666666")


def plot_cost_by_workload(aggregated: List[Dict[str, str]], out_path: Path, remote_cost: float, max_imbalance: float) -> None:
    methods = ["hash", "structure_greedy", "temporal_aware", "temporal_no_activity_order"]
    best = collapse_best_lambda_per_method(aggregated, remote_cost)
    grouped: Dict[Tuple[str, str, str], List[Dict[str, str]]] = defaultdict(list)

    for r in best:
        if r["method"] not in methods:
            continue
        if f(r, "partition_imbalance_mean") > max_imbalance:
            continue
        grouped[(r["dataset"], r["workload"], r["method"])].append(r)

    datasets = sorted({k[0] for k in grouped.keys()})
    workloads = ["recent", "mixed", "historical"]
    fig, axes = plt.subplots(1, len(datasets), figsize=(6.6 * len(datasets), 6), dpi=240, sharey=True)
    if len(datasets) == 1:
        axes = [axes]

    width = 0.18
    x = list(range(len(workloads)))
    for ax, ds in zip(axes, datasets):
        for mi, method in enumerate(methods):
            vals = []
            for w in workloads:
                rows = grouped.get((ds, w, method), [])
                vals.append(sum(f(r, "avg_query_cost_mean") for r in rows) / len(rows) if rows else 0.0)
            x_shift = [v + (mi - 1.5) * width for v in x]
            ax.bar(x_shift, vals, width=width, label=method, color=color_for_method(method), edgecolor="black", linewidth=0.2)

        ax.set_xticks(x)
        ax.set_xticklabels(workloads)
        ax.set_title(ds)
        ax.grid(axis="y", alpha=0.25)
        ax.set_xlabel("Workload")

    axes[0].set_ylabel("Average Query Cost")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.suptitle("Figure 5.1: Avg Query Cost by Workload and Method (Feasible)", y=1.06, fontsize=14)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_tradeoff(aggregated: List[Dict[str, str]], out_path: Path, remote_cost: float, max_imbalance: float) -> None:
    best = collapse_best_lambda_per_method(aggregated, remote_cost)
    grouped: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for r in best:
        if f(r, "partition_imbalance_mean") <= max_imbalance:
            grouped[r["method"]].append(r)

    summary = []
    for method, rows in grouped.items():
        summary.append(
            (
                method,
                sum(f(r, "partition_imbalance_mean") for r in rows) / len(rows),
                sum(f(r, "avg_query_cost_mean") for r in rows) / len(rows),
                sum(f(r, "remote_ratio_mean") for r in rows) / len(rows),
            )
        )

    fig, ax = plt.subplots(figsize=(8.5, 6.2), dpi=240)
    for method, imb, cost, rr in summary:
        size = 170 + rr * 170
        ax.scatter(imb, cost, s=size, c=color_for_method(method), alpha=0.8, edgecolors="black", linewidths=0.4)
        ax.annotate(method, (imb, cost), textcoords="offset points", xytext=(8, 6), fontsize=9)

    ax.set_xlabel("Average Imbalance")
    ax.set_ylabel("Average Query Cost")
    ax.set_title("Figure 5.2: Cost vs Imbalance Trade-off (Feasible Methods)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_lambda_sensitivity(aggregated: List[Dict[str, str]], out_path: Path, remote_cost: float) -> None:
    rows = [
        r
        for r in aggregated
        if r["dataset"] == "temporal_drift"
        and r["workload"] == "recent"
        and i(r, "k") == 8
        and r["method"] == "temporal_aware"
        and abs(f(r, "remote_cost") - remote_cost) < 1e-9
    ]
    rows = sorted(rows, key=lambda r: f(r, "lambda_decay"))
    lambdas = [f(r, "lambda_decay") for r in rows]
    costs = [f(r, "avg_query_cost_mean") for r in rows]
    cis = [f(r, "avg_query_cost_ci95") for r in rows]
    remotes = [f(r, "remote_ratio_mean") for r in rows]

    fig, ax1 = plt.subplots(figsize=(8.3, 5.8), dpi=240)
    ax1.errorbar(lambdas, costs, yerr=cis, marker="o", linewidth=2.2, color="#E15759", label="Avg Query Cost")
    ax1.set_xlabel("Lambda decay")
    ax1.set_ylabel("Average Query Cost", color="#E15759")
    ax1.tick_params(axis="y", labelcolor="#E15759")
    ax1.grid(alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(lambdas, remotes, marker="s", linestyle="--", color="#4E79A7", label="Remote Ratio")
    ax2.set_ylabel("Remote Ratio", color="#4E79A7")
    ax2.tick_params(axis="y", labelcolor="#4E79A7")

    fig.suptitle("Figure 5.3: Lambda Sensitivity (temporal_drift, recent, k=8)")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_pipeline_overview(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 3.6), dpi=240)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2)
    ax.axis("off")

    labels = ["Dataset\nGeneration", "Partitioning", "Workload\nGeneration", "Query\nSimulation", "Aggregation\nReporting"]
    xs = [0.6, 2.45, 4.3, 6.15, 8.0]

    for x, label in zip(xs, labels):
        rect = patches.FancyBboxPatch((x, 0.7), 1.25, 0.6, boxstyle="round,pad=0.05", facecolor="#f4f6f8", edgecolor="#333")
        ax.add_patch(rect)
        ax.text(x + 0.625, 1.0, label, ha="center", va="center", fontsize=10)

    for x in [1.85, 3.7, 5.55, 7.4]:
        ax.annotate("", xy=(x + 0.45, 1.0), xytext=(x, 1.0), arrowprops=dict(arrowstyle="->", lw=1.8))

    ax.text(5, 1.73, "Figure 4.1: Experimental Pipeline Overview", ha="center", fontsize=13, fontweight="bold")
    ax.text(5, 0.25, "Repeated over datasets x workloads x k x methods x lambda x seeds x cost ratios", ha="center", fontsize=10)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export thesis tables and figures to PNG")
    parser.add_argument("--results-dir", required=True, help="results/tuned or results/full")
    parser.add_argument("--assets-dir", required=True, help="thesis_assets/tuned or thesis_assets/full")
    parser.add_argument("--out-dir", required=True, help="thesis_assets_png/tuned or thesis_assets_png/full")
    parser.add_argument("--remote-cost", type=float, default=10.0)
    parser.add_argument("--max-imbalance", type=float, default=1.2)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    assets_dir = Path(args.assets_dir)
    out_dir = Path(args.out_dir)
    table_png_dir = out_dir / "tables_png"
    fig_png_dir = out_dir / "figures_png"

    table_csv_files = sorted((assets_dir / "tables").glob("*.csv"))
    for csv_path in table_csv_files:
        render_table_png(csv_path, table_png_dir / f"{csv_path.stem}.png")

    aggregated = read_csv(results_dir / "aggregated_results.csv")
    plot_cost_by_workload(aggregated, fig_png_dir / "fig_5_1_cost_by_workload.png", args.remote_cost, args.max_imbalance)
    plot_tradeoff(aggregated, fig_png_dir / "fig_5_2_tradeoff_cost_imbalance.png", args.remote_cost, args.max_imbalance)
    plot_lambda_sensitivity(aggregated, fig_png_dir / "fig_5_3_lambda_sensitivity.png", args.remote_cost)
    plot_pipeline_overview(fig_png_dir / "fig_4_1_pipeline_overview.png")

    manifest = []
    for p in sorted(table_png_dir.glob("*.png")):
        manifest.append({"artifact": p.stem, "type": "table_png", "path": str(p)})
    for p in sorted(fig_png_dir.glob("*.png")):
        manifest.append({"artifact": p.stem, "type": "figure_png", "path": str(p)})

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "artifact_manifest_png.csv").open("w", encoding="utf-8", newline="") as fobj:
        writer = csv.DictWriter(fobj, fieldnames=["artifact", "type", "path"])
        writer.writeheader()
        writer.writerows(manifest)

    (out_dir / "README.md").write_text(
        "\n".join(
            [
                "# Thesis PNG Assets",
                "",
                f"Source results: `{results_dir}`",
                f"Source tables/assets: `{assets_dir}`",
                "",
                "## Contents",
                "- `tables_png/`: all generated tables in PNG format",
                "- `figures_png/`: all generated figures/charts in PNG format",
                "- `artifact_manifest_png.csv`: index of all PNG artifacts",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"PNG assets generated in: {out_dir}")


if __name__ == "__main__":
    main()
