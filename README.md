# Temporal Partitioning Experiment Framework

This repository now includes a reproducible experiment runner for your thesis topic:

"Evaluation of a Temporal-Aware Partitioning Heuristic for Time-Aware Graph Queries"

## What this runner supports

- Multiple datasets (currently two synthetic generators)
- Multiple workloads (`recent`, `mixed`, `historical`)
- Multiple partition counts (`k` sweep)
- Multiple cost ratios (`remote_costs` sweep)
- Multiple seeds with confidence intervals
- Ablation variants for the temporal heuristic

## Methods implemented

- `hash`
- `random`
- `structure_greedy` (stronger non-temporal baseline)
- `temporal_aware`
- `temporal_no_recency` (ablation)
- `temporal_no_activity_order` (ablation)
- `temporal_no_balance` (ablation)

## Run

Use your Python environment from the project root.

Quick smoke run:

```bash
python temporal_partitioning_simulator.py --smoke --output-dir results/smoke
```

Full run with default config:

```bash
python temporal_partitioning_simulator.py --config configs/default_experiment.json --output-dir results/full
```

Run tuned setup with temporal-drift dataset:

```bash
python temporal_partitioning_simulator.py --config configs/tuned_temporal_experiment.json --output-dir results/tuned
```

Generate Chapter 5 summary artifacts from full run:

```bash
python scripts/analyze_results.py --aggregated results/full/aggregated_results.csv --improvement results/full/improvement_vs_hash.csv --out-dir results/full --remote-cost 10 --max-imbalance 1.2
```

Prepare figure-ready CSV files (for Excel/Sheets plotting):

```bash
python scripts/prepare_figure_data.py --aggregated results/tuned/aggregated_results.csv --out-dir results/tuned --remote-cost 10 --max-imbalance 1.2
```

Generate thesis-ready tables and charts (CSV + Markdown + LaTeX + SVG):

```bash
python scripts/build_thesis_assets.py --results-dir results/tuned --out-dir thesis_assets/tuned --remote-cost 10 --max-imbalance 1.2
python scripts/build_thesis_assets.py --results-dir results/full --out-dir thesis_assets/full --remote-cost 10 --max-imbalance 1.2
```

Generate Word-ready PNG tables and figures:

If matplotlib is missing, install once:

```bash
python3 -m pip install --user --break-system-packages matplotlib
```

```bash
python scripts/export_assets_png.py --results-dir results/tuned --assets-dir thesis_assets/tuned --out-dir thesis_assets_png/tuned --remote-cost 10 --max-imbalance 1.2
python scripts/export_assets_png.py --results-dir results/full --assets-dir thesis_assets/full --out-dir thesis_assets_png/full --remote-cost 10 --max-imbalance 1.2
```

## Outputs

- `raw_results.csv`: one row per run combination
- `aggregated_results.csv`: mean and 95% CI by condition
- `improvement_vs_hash.csv`: percentage improvement vs hash baseline
- `best_method_by_condition.csv`: best cost method per dataset/workload/k (lambda collapsed)
- `best_feasible_method_by_condition.csv`: best cost method under imbalance limit
- `method_win_rates.csv`: method wins across all conditions
- `method_win_rates_constrained.csv`: method wins with imbalance constraint
- `avg_improvement_vs_hash.csv`: average improvement vs hash (best lambda per method)
- `fig_cost_by_workload.csv`: figure data for workload-by-method comparison
- `fig_tradeoff_cost_imbalance.csv`: figure data for cost/locality/imbalance trade-off
- `fig_lambda_sensitivity_temporal_drift_recent_k8.csv`: figure data for lambda sensitivity
- `used_config.json`: exact config snapshot used for reproducibility

### Thesis Assets Output

`scripts/build_thesis_assets.py` writes:

- `tables/*.csv`: spreadsheet-ready tables
- `figures/*.svg`: vector charts for direct thesis insertion
- `artifact_manifest.csv`: index of all generated assets

Additional Chapter 5 quantification tables are also generated (workload effect, partition-count effect, ablation impact, feasibility coverage, and runtime overhead).

### Thesis PNG Assets Output

`scripts/export_assets_png.py` writes:

- `tables_png/*.png`: table images for direct Word insertion
- `figures_png/*.png`: chart images for direct Word insertion
- `artifact_manifest_png.csv`: PNG index with all paths

These are written under the folder passed to `--output-dir`.

## Main metrics

- `avg_remote_accesses`
- `remote_ratio`
- `avg_query_cost`
- `locality_ratio`
- `partition_imbalance`
- `partition_runtime_sec`

## Configuration

Edit `configs/default_experiment.json` to control:

- Number of seeds
- Datasets and graph parameters
- Workload profiles
- Partition counts (`k`)
- Method list
- Temporal parameters (`lambda_values`, `balance_tolerance`, etc.)
- Cost model (`local_cost`, `remote_costs`)
