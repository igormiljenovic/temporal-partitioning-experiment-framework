from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


@dataclass(frozen=True)
class TemporalEdge:
    src: int
    dst: int
    timestamp: int


@dataclass(frozen=True)
class Query:
    query_type: str
    node: int | None
    t_start: int
    t_end: int


class TemporalGraph:
    def __init__(self, num_nodes: int, edges: List[TemporalEdge]) -> None:
        self.num_nodes = num_nodes
        self.nodes = list(range(num_nodes))
        self.edges = edges
        self.max_time = max((e.timestamp for e in edges), default=1)

        self.edges_by_node: Dict[int, List[TemporalEdge]] = defaultdict(list)
        for edge in edges:
            self.edges_by_node[edge.src].append(edge)
            self.edges_by_node[edge.dst].append(edge)

        self.activity = Counter()
        for edge in edges:
            self.activity[edge.src] += 1
            self.activity[edge.dst] += 1

    def get_edges_in_window(self, t_start: int, t_end: int) -> List[TemporalEdge]:
        return [e for e in self.edges if t_start <= e.timestamp <= t_end]


def weighted_choice(items: Iterable[int], weights: List[float], rng: random.Random) -> int:
    return rng.choices(list(items), weights=weights, k=1)[0]


def generate_community_temporal_graph(config: Dict[str, Any], seed: int) -> TemporalGraph:
    num_nodes = int(config["num_nodes"])
    num_edges = int(config["num_edges"])
    num_communities = int(config.get("num_communities", 4))
    max_time = int(config["max_time"])
    intra_prob = float(config.get("intra_community_prob", 0.8))
    hotspot_recent_bias = float(config.get("hotspot_recent_bias", 0.65))

    if num_nodes < num_communities:
        raise ValueError("num_nodes must be >= num_communities")

    rng = random.Random(seed)
    all_nodes = list(range(num_nodes))
    rng.shuffle(all_nodes)
    community_of = {node: idx % num_communities for idx, node in enumerate(all_nodes)}

    activity_weights = [rng.uniform(0.5, 3.0) for _ in range(num_nodes)]
    hotspot_size = max(5, num_nodes // 10)
    hotspot_nodes = set(rng.sample(range(num_nodes), hotspot_size))

    edges: List[TemporalEdge] = []
    while len(edges) < num_edges:
        src = weighted_choice(range(num_nodes), activity_weights, rng)

        if rng.random() < intra_prob:
            candidates = [n for n in range(num_nodes) if community_of[n] == community_of[src] and n != src]
            dst = rng.choice(candidates) if candidates else rng.randrange(num_nodes)
        else:
            dst = rng.randrange(num_nodes)
            while dst == src:
                dst = rng.randrange(num_nodes)

        if src in hotspot_nodes or dst in hotspot_nodes:
            if rng.random() < hotspot_recent_bias:
                timestamp = rng.randint(max(1, int(max_time * 0.7)), max_time)
            else:
                timestamp = rng.randint(1, max_time)
        else:
            timestamp = rng.randint(1, max_time)

        if src != dst:
            edges.append(TemporalEdge(src=src, dst=dst, timestamp=timestamp))

    return TemporalGraph(num_nodes=num_nodes, edges=edges)


def generate_uniform_temporal_graph(config: Dict[str, Any], seed: int) -> TemporalGraph:
    num_nodes = int(config["num_nodes"])
    num_edges = int(config["num_edges"])
    max_time = int(config["max_time"])
    rng = random.Random(seed)

    edges: List[TemporalEdge] = []
    while len(edges) < num_edges:
        src = rng.randrange(num_nodes)
        dst = rng.randrange(num_nodes)
        if src == dst:
            continue
        timestamp = rng.randint(1, max_time)
        edges.append(TemporalEdge(src=src, dst=dst, timestamp=timestamp))

    return TemporalGraph(num_nodes=num_nodes, edges=edges)


def generate_temporal_drift_graph(config: Dict[str, Any], seed: int) -> TemporalGraph:
    num_nodes = int(config["num_nodes"])
    num_edges = int(config["num_edges"])
    max_time = int(config["max_time"])
    num_communities = int(config.get("num_communities", 6))
    num_phases = int(config.get("num_phases", 3))
    intra_prob = float(config.get("intra_community_prob", 0.85))
    inter_prob = 1.0 - intra_prob

    rng = random.Random(seed)
    nodes = list(range(num_nodes))
    base_assignment = {node: idx % num_communities for idx, node in enumerate(nodes)}

    phase_assignments: List[Dict[int, int]] = []
    for phase in range(num_phases):
        shuffled = nodes[:]
        rng.shuffle(shuffled)
        reassign_fraction = 0.20 + 0.25 * phase
        reassign_count = int(num_nodes * min(0.80, reassign_fraction))
        reassign_nodes = set(shuffled[:reassign_count])

        mapping: Dict[int, int] = {}
        for node in nodes:
            if node in reassign_nodes:
                mapping[node] = rng.randrange(num_communities)
            else:
                mapping[node] = base_assignment[node]
        phase_assignments.append(mapping)

    phase_edges = [num_edges // num_phases for _ in range(num_phases)]
    for i in range(num_edges % num_phases):
        phase_edges[i] += 1

    edges: List[TemporalEdge] = []
    phase_span = max(1, max_time // num_phases)

    for phase in range(num_phases):
        assignment = phase_assignments[phase]
        count = phase_edges[phase]
        t_start = phase * phase_span + 1
        t_end = max_time if phase == num_phases - 1 else (phase + 1) * phase_span

        for _ in range(count):
            src = rng.randrange(num_nodes)
            if rng.random() < inter_prob:
                dst = rng.randrange(num_nodes)
                while dst == src:
                    dst = rng.randrange(num_nodes)
            else:
                same_comm = [n for n in nodes if assignment[n] == assignment[src] and n != src]
                if same_comm:
                    dst = rng.choice(same_comm)
                else:
                    dst = rng.randrange(num_nodes)
                    while dst == src:
                        dst = rng.randrange(num_nodes)

            timestamp = rng.randint(t_start, t_end)
            edges.append(TemporalEdge(src=src, dst=dst, timestamp=timestamp))

    return TemporalGraph(num_nodes=num_nodes, edges=edges)


def generate_graph(dataset_cfg: Dict[str, Any], seed: int) -> TemporalGraph:
    dtype = dataset_cfg["type"]
    if dtype == "synthetic_community":
        return generate_community_temporal_graph(dataset_cfg, seed)
    if dtype == "synthetic_uniform":
        return generate_uniform_temporal_graph(dataset_cfg, seed)
    if dtype == "synthetic_temporal_drift":
        return generate_temporal_drift_graph(dataset_cfg, seed)
    raise ValueError(f"Unsupported dataset type: {dtype}")


def generate_workload(
    graph: TemporalGraph,
    profile: str,
    num_queries: int,
    max_time: int,
    seed: int,
) -> List[Query]:
    rng = random.Random(seed)
    queries: List[Query] = []
    node_weights = [graph.activity[n] + 1 for n in graph.nodes]

    for _ in range(num_queries):
        neighborhood_prob = 0.7
        run_neighborhood = rng.random() < neighborhood_prob

        if profile == "recent":
            end = rng.randint(max(1, int(max_time * 0.85)), max_time)
            width = rng.randint(7, 21)
        elif profile == "historical":
            end = rng.randint(max(1, int(max_time * 0.6)), max_time)
            width = rng.randint(int(max_time * 0.35), int(max_time * 0.8))
        elif profile == "mixed":
            end = rng.randint(1, max_time)
            width = rng.randint(7, int(max_time * 0.6))
        else:
            raise ValueError(f"Unknown workload profile: {profile}")

        start = max(1, end - width)
        if run_neighborhood:
            node = weighted_choice(graph.nodes, node_weights, rng)
            queries.append(Query("temporal_neighborhood", node, start, end))
        else:
            queries.append(Query("time_window_subgraph", None, start, end))

    return queries


def hash_partition(graph: TemporalGraph, k: int) -> Dict[int, int]:
    return {node: node % k for node in graph.nodes}


def random_partition(graph: TemporalGraph, k: int, seed: int) -> Dict[int, int]:
    rng = random.Random(seed)
    return {node: rng.randrange(k) for node in graph.nodes}


def greedy_affinity_partition(
    graph: TemporalGraph,
    k: int,
    lambda_decay: float,
    base_weight: float,
    use_recency: bool,
    use_activity_order: bool,
    use_balance_constraint: bool,
    balance_tolerance: float,
) -> Dict[int, int]:
    current_time = graph.max_time
    partition_map: Dict[int, int] = {}
    partition_sizes = [0] * k

    if use_balance_constraint:
        max_partition_size = math.ceil((graph.num_nodes / k) * balance_tolerance)
    else:
        max_partition_size = graph.num_nodes

    affinity: Dict[Tuple[int, int], float] = defaultdict(float)
    for edge in graph.edges:
        a, b = (edge.src, edge.dst) if edge.src < edge.dst else (edge.dst, edge.src)
        affinity[(a, b)] += base_weight
        if use_recency:
            decay = math.exp(-lambda_decay * (current_time - edge.timestamp))
            affinity[(a, b)] += decay
        else:
            affinity[(a, b)] += 1.0

    if use_activity_order:
        ordered_nodes = sorted(graph.nodes, key=lambda n: graph.activity[n], reverse=True)
    else:
        ordered_nodes = list(graph.nodes)

    for idx, node in enumerate(ordered_nodes):
        if idx < k:
            partition_map[node] = idx
            partition_sizes[idx] += 1
            continue

        best_partition = 0
        best_score = float("-inf")
        for p in range(k):
            if partition_sizes[p] >= max_partition_size:
                continue

            score = 0.0
            for other_node, other_p in partition_map.items():
                if other_p != p:
                    continue
                a, b = (node, other_node) if node < other_node else (other_node, node)
                score += affinity.get((a, b), 0.0)

            if use_balance_constraint:
                score -= 0.01 * partition_sizes[p]

            if score > best_score:
                best_score = score
                best_partition = p

        partition_map[node] = best_partition
        partition_sizes[best_partition] += 1

    return partition_map


def build_partition_map(
    graph: TemporalGraph,
    k: int,
    method: str,
    seed: int,
    temporal_cfg: Dict[str, Any],
    lambda_decay: float,
) -> Dict[int, int]:
    if method == "hash":
        return hash_partition(graph, k)
    if method == "random":
        return random_partition(graph, k, seed)
    if method == "structure_greedy":
        return greedy_affinity_partition(
            graph=graph,
            k=k,
            lambda_decay=lambda_decay,
            base_weight=float(temporal_cfg["base_weight"]),
            use_recency=False,
            use_activity_order=True,
            use_balance_constraint=True,
            balance_tolerance=float(temporal_cfg["balance_tolerance"]),
        )
    if method == "temporal_aware":
        return greedy_affinity_partition(
            graph=graph,
            k=k,
            lambda_decay=lambda_decay,
            base_weight=float(temporal_cfg["base_weight"]),
            use_recency=True,
            use_activity_order=True,
            use_balance_constraint=True,
            balance_tolerance=float(temporal_cfg["balance_tolerance"]),
        )
    if method == "temporal_no_recency":
        return greedy_affinity_partition(
            graph=graph,
            k=k,
            lambda_decay=lambda_decay,
            base_weight=float(temporal_cfg["base_weight"]),
            use_recency=False,
            use_activity_order=True,
            use_balance_constraint=True,
            balance_tolerance=float(temporal_cfg["balance_tolerance"]),
        )
    if method == "temporal_no_activity_order":
        return greedy_affinity_partition(
            graph=graph,
            k=k,
            lambda_decay=lambda_decay,
            base_weight=float(temporal_cfg["base_weight"]),
            use_recency=True,
            use_activity_order=False,
            use_balance_constraint=True,
            balance_tolerance=float(temporal_cfg["balance_tolerance"]),
        )
    if method == "temporal_no_balance":
        return greedy_affinity_partition(
            graph=graph,
            k=k,
            lambda_decay=lambda_decay,
            base_weight=float(temporal_cfg["base_weight"]),
            use_recency=True,
            use_activity_order=True,
            use_balance_constraint=False,
            balance_tolerance=float(temporal_cfg["balance_tolerance"]),
        )
    raise ValueError(f"Unknown partitioning method: {method}")


def execute_query(graph: TemporalGraph, partition_map: Dict[int, int], query: Query) -> Tuple[int, int]:
    local_accesses = 0
    remote_accesses = 0

    if query.query_type == "temporal_neighborhood":
        if query.node is None:
            raise ValueError("temporal_neighborhood requires node")
        for edge in graph.edges_by_node[query.node]:
            if query.t_start <= edge.timestamp <= query.t_end:
                if partition_map[edge.src] == partition_map[edge.dst]:
                    local_accesses += 1
                else:
                    remote_accesses += 1
    elif query.query_type == "time_window_subgraph":
        for edge in graph.get_edges_in_window(query.t_start, query.t_end):
            if partition_map[edge.src] == partition_map[edge.dst]:
                local_accesses += 1
            else:
                remote_accesses += 1
    else:
        raise ValueError(f"Unknown query_type: {query.query_type}")

    return local_accesses, remote_accesses


def partition_imbalance(partition_map: Dict[int, int], k: int) -> float:
    counts = [0] * k
    for p in partition_map.values():
        counts[p] += 1
    avg = sum(counts) / k
    return (max(counts) / avg) if avg else 0.0


def evaluate_partitioning(
    graph: TemporalGraph,
    partition_map: Dict[int, int],
    workload: List[Query],
    k: int,
    local_cost: float,
    remote_cost: float,
) -> Dict[str, float]:
    total_local = 0
    total_remote = 0
    total_cost = 0.0
    for query in workload:
        local_accesses, remote_accesses = execute_query(graph, partition_map, query)
        total_local += local_accesses
        total_remote += remote_accesses
        total_cost += local_cost * local_accesses + remote_cost * remote_accesses

    total_accesses = total_local + total_remote
    qcount = len(workload)
    return {
        "avg_local_accesses": total_local / qcount if qcount else 0.0,
        "avg_remote_accesses": total_remote / qcount if qcount else 0.0,
        "remote_ratio": total_remote / total_accesses if total_accesses else 0.0,
        "locality_ratio": total_local / total_accesses if total_accesses else 0.0,
        "avg_query_cost": total_cost / qcount if qcount else 0.0,
        "partition_imbalance": partition_imbalance(partition_map, k),
    }


def ci95(values: List[float]) -> Tuple[float, float, float]:
    if not values:
        return 0.0, 0.0, 0.0
    mean = statistics.mean(values)
    if len(values) == 1:
        return mean, 0.0, mean
    std = statistics.stdev(values)
    margin = 1.96 * std / math.sqrt(len(values))
    return mean, margin, std


def load_config(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def run_experiment(config: Dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    global_cfg = config["global"]
    seeds = list(range(int(global_cfg["num_seeds"])))
    local_cost = float(global_cfg["local_cost"])
    remote_costs = [float(x) for x in global_cfg["remote_costs"]]
    query_count = int(global_cfg["query_count"])

    partition_counts = [int(x) for x in config["partition_counts"]]
    partitioners = list(config["partitioners"])
    lambda_values = [float(x) for x in config["temporal_params"]["lambda_values"]]

    raw_rows: List[Dict[str, Any]] = []
    grouped: Dict[Tuple[Any, ...], Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))

    for dataset_cfg in config["datasets"]:
        dataset_name = dataset_cfg["name"]
        dataset_max_time = int(dataset_cfg["max_time"])

        for seed in seeds:
            graph = generate_graph(dataset_cfg, seed)

            for workload_cfg in config["workloads"]:
                workload_name = workload_cfg["name"]
                profile = workload_cfg["profile"]
                workload_seed = seed + int(workload_cfg.get("seed_offset", 1000))
                workload = generate_workload(
                    graph=graph,
                    profile=profile,
                    num_queries=query_count,
                    max_time=dataset_max_time,
                    seed=workload_seed,
                )

                for k in partition_counts:
                    for method in partitioners:
                        method_lambdas = lambda_values if method.startswith("temporal") else [0.0]
                        for lambda_decay in method_lambdas:
                            partition_start = time.perf_counter()
                            partition_map = build_partition_map(
                                graph=graph,
                                k=k,
                                method=method,
                                seed=seed,
                                temporal_cfg=config["temporal_params"],
                                lambda_decay=lambda_decay,
                            )
                            partition_runtime_sec = time.perf_counter() - partition_start

                            for remote_cost in remote_costs:
                                metrics = evaluate_partitioning(
                                    graph=graph,
                                    partition_map=partition_map,
                                    workload=workload,
                                    k=k,
                                    local_cost=local_cost,
                                    remote_cost=remote_cost,
                                )
                                row = {
                                    "dataset": dataset_name,
                                    "seed": seed,
                                    "workload": workload_name,
                                    "profile": profile,
                                    "k": k,
                                    "method": method,
                                    "lambda_decay": lambda_decay,
                                    "local_cost": local_cost,
                                    "remote_cost": remote_cost,
                                    "partition_runtime_sec": partition_runtime_sec,
                                    **metrics,
                                }
                                raw_rows.append(row)

                                gkey = (
                                    dataset_name,
                                    workload_name,
                                    profile,
                                    k,
                                    method,
                                    lambda_decay,
                                    local_cost,
                                    remote_cost,
                                )
                                for metric_name in (
                                    "avg_local_accesses",
                                    "avg_remote_accesses",
                                    "remote_ratio",
                                    "locality_ratio",
                                    "avg_query_cost",
                                    "partition_imbalance",
                                    "partition_runtime_sec",
                                ):
                                    grouped[gkey][metric_name].append(float(row[metric_name]))

    write_raw_results(output_dir / "raw_results.csv", raw_rows)
    aggregated_rows = write_aggregated_results(output_dir / "aggregated_results.csv", grouped)
    write_improvement_vs_hash(output_dir / "improvement_vs_hash.csv", aggregated_rows)

    config_path = output_dir / "used_config.json"
    with config_path.open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print(f"Done. Raw results: {output_dir / 'raw_results.csv'}")
    print(f"Done. Aggregated results: {output_dir / 'aggregated_results.csv'}")
    print(f"Done. Improvement table: {output_dir / 'improvement_vs_hash.csv'}")


def write_raw_results(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_aggregated_results(path: Path, grouped: Dict[Tuple[Any, ...], Dict[str, List[float]]]) -> List[Dict[str, Any]]:
    fieldnames = [
        "dataset",
        "workload",
        "profile",
        "k",
        "method",
        "lambda_decay",
        "local_cost",
        "remote_cost",
        "n",
        "avg_local_accesses_mean",
        "avg_local_accesses_ci95",
        "avg_remote_accesses_mean",
        "avg_remote_accesses_ci95",
        "remote_ratio_mean",
        "remote_ratio_ci95",
        "locality_ratio_mean",
        "locality_ratio_ci95",
        "avg_query_cost_mean",
        "avg_query_cost_ci95",
        "partition_imbalance_mean",
        "partition_imbalance_ci95",
        "partition_runtime_sec_mean",
        "partition_runtime_sec_ci95",
    ]

    rows: List[Dict[str, Any]] = []

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for key, metrics in grouped.items():
            dataset, workload, profile, k, method, lambda_decay, local_cost, remote_cost = key
            n = len(metrics["avg_query_cost"])

            local_mean, local_ci, _ = ci95(metrics["avg_local_accesses"])
            remote_mean, remote_ci, _ = ci95(metrics["avg_remote_accesses"])
            remote_ratio_mean, remote_ratio_ci, _ = ci95(metrics["remote_ratio"])
            locality_mean, locality_ci, _ = ci95(metrics["locality_ratio"])
            cost_mean, cost_ci, _ = ci95(metrics["avg_query_cost"])
            imb_mean, imb_ci, _ = ci95(metrics["partition_imbalance"])
            runtime_mean, runtime_ci, _ = ci95(metrics["partition_runtime_sec"])

            row = {
                "dataset": dataset,
                "workload": workload,
                "profile": profile,
                "k": k,
                "method": method,
                "lambda_decay": lambda_decay,
                "local_cost": local_cost,
                "remote_cost": remote_cost,
                "n": n,
                "avg_local_accesses_mean": local_mean,
                "avg_local_accesses_ci95": local_ci,
                "avg_remote_accesses_mean": remote_mean,
                "avg_remote_accesses_ci95": remote_ci,
                "remote_ratio_mean": remote_ratio_mean,
                "remote_ratio_ci95": remote_ratio_ci,
                "locality_ratio_mean": locality_mean,
                "locality_ratio_ci95": locality_ci,
                "avg_query_cost_mean": cost_mean,
                "avg_query_cost_ci95": cost_ci,
                "partition_imbalance_mean": imb_mean,
                "partition_imbalance_ci95": imb_ci,
                "partition_runtime_sec_mean": runtime_mean,
                "partition_runtime_sec_ci95": runtime_ci,
            }
            writer.writerow({k2: f"{v:.6f}" if isinstance(v, float) else v for k2, v in row.items()})
            rows.append(row)

    return rows


def write_improvement_vs_hash(path: Path, aggregated_rows: List[Dict[str, Any]]) -> None:
    index: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    for row in aggregated_rows:
        key = (
            row["dataset"],
            row["workload"],
            row["profile"],
            row["k"],
            row["local_cost"],
            row["remote_cost"],
            row["method"],
            row["lambda_decay"],
        )
        index[key] = row

    out_rows: List[Dict[str, Any]] = []
    for row in aggregated_rows:
        if row["method"] == "hash":
            continue
        hash_key = (
            row["dataset"],
            row["workload"],
            row["profile"],
            row["k"],
            row["local_cost"],
            row["remote_cost"],
            "hash",
            0.0,
        )
        hash_row = index.get(hash_key)
        if not hash_row:
            continue

        hash_cost = float(hash_row["avg_query_cost_mean"])
        current_cost = float(row["avg_query_cost_mean"])
        hash_remote = float(hash_row["remote_ratio_mean"])
        current_remote = float(row["remote_ratio_mean"])

        out_rows.append(
            {
                "dataset": row["dataset"],
                "workload": row["workload"],
                "profile": row["profile"],
                "k": row["k"],
                "local_cost": row["local_cost"],
                "remote_cost": row["remote_cost"],
                "method": row["method"],
                "lambda_decay": row["lambda_decay"],
                "cost_reduction_vs_hash_pct": 100.0 * (hash_cost - current_cost) / hash_cost if hash_cost else 0.0,
                "remote_ratio_reduction_vs_hash_pct": 100.0 * (hash_remote - current_remote) / hash_remote if hash_remote else 0.0,
                "imbalance_mean": row["partition_imbalance_mean"],
            }
        )

    if not out_rows:
        return

    fieldnames = list(out_rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in out_rows:
            writer.writerow({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in row.items()})


def smoke_config(base: Dict[str, Any]) -> Dict[str, Any]:
    cfg = json.loads(json.dumps(base))
    cfg["global"]["num_seeds"] = 2
    cfg["global"]["query_count"] = 60
    cfg["partition_counts"] = [4]
    cfg["datasets"] = cfg["datasets"][:1]
    cfg["temporal_params"]["lambda_values"] = cfg["temporal_params"]["lambda_values"][:1]
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Temporal graph partitioning experiment runner")
    parser.add_argument("--config", type=str, default="configs/default_experiment.json")
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--smoke", action="store_true", help="Run a reduced quick experiment")
    args = parser.parse_args()

    config = load_config(Path(args.config))
    if args.smoke:
        config = smoke_config(config)
    run_experiment(config, Path(args.output_dir))


if __name__ == "__main__":
    main()
