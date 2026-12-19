"""Trust-aware routing for the simulated WSN.

Greedy geographic routing with a twist: instead of always forwarding
to the neighbour closest to the sink, each candidate next hop is scored
on three factors -- trust, residual energy, and progress toward the
sink -- and neighbours below a trust threshold are excluded entirely.
This steers packets around nodes that have been observed dropping
traffic (the malicious nodes in the simulation).
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from wsn import Network, Node

TRUST_THRESHOLD = 0.35  # below this, a neighbour is never chosen


@dataclass
class RouteResult:
    delivered: bool
    path: list[int]  # node ids visited, source first, sink (-1) last if delivered
    drops: int = 0


def _score(current: Node, candidate: Node, sink: Node,
           w_trust: float = 0.5, w_energy: float = 0.2,
           w_progress: float = 0.3) -> float:
    """Higher is better. Progress is normalised distance gained."""
    dist_now = current.distance_to(sink)
    dist_next = candidate.distance_to(sink)
    progress = 0.0 if dist_now == 0 else (dist_now - dist_next) / dist_now
    return (w_trust * candidate.trust
            + w_energy * candidate.energy
            + w_progress * progress)


def select_next_hop(network: Network, current: Node,
                    visited: set[int]) -> Node | None:
    """Pick the best trusted neighbour that moves the packet forward."""
    candidates = [
        n for n in network.neighbours(current)
        if n.node_id not in visited
        and n.trust >= TRUST_THRESHOLD
        and n.distance_to(network.sink) < current.distance_to(network.sink)
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda n: _score(current, n, network.sink))


def select_next_hop_baseline(network: Network, current: Node,
                             visited: set[int]) -> Node | None:
    """Baseline greedy geographic routing: closest-to-sink neighbour,
    ignoring trust entirely. Used as the comparison protocol."""
    candidates = [
        n for n in network.neighbours(current)
        if n.node_id not in visited
        and n.distance_to(network.sink) < current.distance_to(network.sink)
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda n: n.distance_to(network.sink))


def route_packet(network: Network, source: Node,
                 rng: random.Random, max_hops: int = 50,
                 trust_aware: bool = True) -> RouteResult:
    """Route one packet from ``source`` to the sink, updating trust.

    Each intermediate node decides whether to forward; the outcome is
    observed and folded into that node's trust score, so repeated
    routing rounds gradually expose malicious nodes.
    """
    path = [source.node_id]
    visited = {source.node_id}
    current = source
    drops = 0

    for _ in range(max_hops):
        if current.node_id == network.sink.node_id:
            return RouteResult(delivered=True, path=path, drops=drops)
        nxt = (select_next_hop(network, current, visited) if trust_aware
               else select_next_hop_baseline(network, current, visited))
        if nxt is None:
            return RouteResult(delivered=False, path=path, drops=drops)
        current.spend_energy()
        if nxt.node_id != network.sink.node_id:
            forwarded = nxt.will_forward(rng)
            nxt.observe(forwarded)
            if not forwarded:
                drops += 1
                return RouteResult(delivered=False, path=path + [nxt.node_id],
                                   drops=drops)
        path.append(nxt.node_id)
        visited.add(nxt.node_id)
        current = nxt

    return RouteResult(delivered=False, path=path, drops=drops)


def run_routing_rounds(network: Network, rounds: int = 30,
                       seed: int = 7, trust_aware: bool = True,
                       collect_history: bool = False) -> dict:
    """Send one packet per node per round; return delivery statistics.

    Trust decays slightly toward neutral each round so old behaviour
    is gradually forgiven. With ``collect_history``, per-round metrics
    rows (for CSV export) are included under ``history``.
    """
    rng = random.Random(seed)
    sent = delivered = 0
    history = []
    for round_no in range(1, rounds + 1):
        round_sent = round_delivered = 0
        for node in network.nodes:
            if not node.alive:
                continue
            round_sent += 1
            if route_packet(network, node, rng,
                            trust_aware=trust_aware).delivered:
                round_delivered += 1
        for node in network.nodes:
            node.decay_trust()
        sent += round_sent
        delivered += round_delivered
        if collect_history:
            honest = [n.trust for n in network.nodes if not n.malicious]
            malicious = [n.trust for n in network.nodes if n.malicious]
            history.append({
                "protocol": "trust-aware" if trust_aware else "baseline",
                "round": round_no,
                "sent": round_sent,
                "delivered": round_delivered,
                "delivery_ratio": round(round_delivered / round_sent, 4)
                if round_sent else 0.0,
                "mean_trust_honest": round(sum(honest) / len(honest), 4)
                if honest else 0.0,
                "mean_trust_malicious": round(
                    sum(malicious) / len(malicious), 4) if malicious else 0.0,
            })
    result = {
        "sent": sent,
        "delivered": delivered,
        "delivery_ratio": delivered / sent if sent else 0.0,
    }
    if collect_history:
        result["history"] = history
    return result


def compare_protocols(num_nodes: int = 40, malicious_fraction: float = 0.2,
                      rounds: int = 30, seed: int = 42) -> dict:
    """Run baseline vs trust-aware routing on identical fresh networks."""
    results = {}
    for name, trust_aware in [("baseline", False), ("trust-aware", True)]:
        network = Network.random(num_nodes=num_nodes,
                                 malicious_fraction=malicious_fraction,
                                 seed=seed)
        results[name] = run_routing_rounds(
            network, rounds=rounds, trust_aware=trust_aware,
            collect_history=True)
        results[name]["network"] = network
    return results
