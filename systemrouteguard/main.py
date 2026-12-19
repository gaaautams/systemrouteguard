"""SystemRouteGuard demo / CLI.

1. Simulates a WSN with honest and malicious nodes.
2. Compares baseline greedy routing against trust-aware routing.
3. Trains a malicious-node detector with federated learning (FedAvg).
4. Optionally exports per-round metrics to CSV.

Examples:
    python3 main.py
    python3 main.py --nodes 80 --malicious-ratio 0.3 --rounds 50
    python3 main.py --seed 7 --csv results/
"""

from __future__ import annotations

import argparse
import os
import random

from federated import build_edge_index, run_federated
from metrics import ascii_bar, trust_histogram, write_csv
from routing import compare_protocols, route_packet
from wsn import Network


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Trust-aware routing + federated learning for WSNs")
    parser.add_argument("--nodes", type=int, default=40,
                        help="number of sensor nodes (default 40)")
    parser.add_argument("--malicious-ratio", type=float, default=0.2,
                        help="fraction of malicious nodes (default 0.2)")
    parser.add_argument("--rounds", type=int, default=30,
                        help="routing rounds (default 30)")
    parser.add_argument("--fed-rounds", type=int, default=8,
                        help="federated learning rounds (default 8)")
    parser.add_argument("--clients-per-round", type=int, default=10,
                        help="federated clients sampled per round (default 10)")
    parser.add_argument("--seed", type=int, default=42,
                        help="random seed (default 42)")
    parser.add_argument("--csv", metavar="DIR", default=None,
                        help="also write routing/federated metrics CSVs to DIR")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("=== SystemRouteGuard ===")
    print(f"Nodes: {args.nodes}  Malicious ratio: {args.malicious_ratio}  "
          f"Routing rounds: {args.rounds}  Seed: {args.seed}")

    # --- Routing: baseline vs trust-aware on identical networks -------
    print("\n--- Routing comparison ---")
    results = compare_protocols(num_nodes=args.nodes,
                                malicious_fraction=args.malicious_ratio,
                                rounds=args.rounds, seed=args.seed)
    for name in ("baseline", "trust-aware"):
        stats = results[name]
        print(ascii_bar(f"{name} delivery ratio", stats["delivery_ratio"]))
        print(f"  sent {stats['sent']}, delivered {stats['delivered']}")

    network = results["trust-aware"]["network"]
    rng = random.Random(args.seed)
    example = network.nodes[0]
    route = route_packet(network, example, rng)
    print(f"\nExample trust-aware route from node {example.node_id}: "
          f"{' -> '.join(map(str, route.path))} "
          f"({'delivered' if route.delivered else 'dropped'})")
    print(trust_histogram(network.nodes))
    flagged = [n.node_id for n in network.nodes if n.trust < 0.35]
    print(f"Nodes below trust threshold (excluded from routing): {flagged}")

    # --- Federated malicious-node detection ----------------------------
    print("\n--- Federated learning (FedAvg) ---")
    edge_index = build_edge_index(network)
    print(f"WSN graph: {len(network.nodes)} nodes, "
          f"{edge_index.shape[1]} directed edges")
    fed = run_federated(network, rounds=args.fed_rounds,
                        clients_per_round=args.clients_per_round,
                        seed=args.seed)
    print(f"Backend: {fed['backend']}, "
          f"final global accuracy: {fed['accuracy_history'][-1]:.3f}")

    # --- Optional CSV export -------------------------------------------
    if args.csv:
        routing_rows = (results["baseline"]["history"]
                        + results["trust-aware"]["history"])
        routing_path = write_csv(os.path.join(args.csv, "routing_metrics.csv"),
                                 routing_rows)
        fed_path = write_csv(os.path.join(args.csv, "federated_metrics.csv"),
                             fed["metrics_rows"])
        print(f"\nMetrics written to {routing_path} and {fed_path}")


if __name__ == "__main__":
    main()
