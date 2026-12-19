"""Wireless sensor network (WSN) simulation primitives.

A small, dependency-light model of a WSN: nodes scattered in a square
field, each with a battery level, a behaviour profile (honest or
malicious) and a trust score maintained by its neighbours' observations.

Trust model
-----------
Every node starts with a neutral trust score of 0.5. When a node is
observed forwarding a packet correctly its trust rises; when it drops
or tampers with a packet its trust falls. Updates use an exponential
moving average so recent behaviour matters most:

    trust <- (1 - alpha) * trust + alpha * outcome   (outcome in {0, 1})

Malicious nodes drop packets with high probability, which drives their
trust down over time and lets the routing layer avoid them.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


@dataclass
class Node:
    """A single sensor node."""

    node_id: int
    x: float
    y: float
    energy: float = 1.0  # normalised battery level, 0..1
    malicious: bool = False
    trust: float = 0.5  # neutral prior
    packets_forwarded: int = 0
    packets_dropped: int = 0

    def distance_to(self, other: "Node") -> float:
        return math.hypot(self.x - other.x, self.y - other.y)

    @property
    def alive(self) -> bool:
        return self.energy > 0.0

    def observe(self, success: bool, alpha: float = 0.3) -> None:
        """Update trust from one observed forwarding outcome."""
        outcome = 1.0 if success else 0.0
        self.trust = (1.0 - alpha) * self.trust + alpha * outcome
        if success:
            self.packets_forwarded += 1
        else:
            self.packets_dropped += 1

    def will_forward(self, rng: random.Random) -> bool:
        """Decide whether this node forwards a packet it received."""
        if not self.alive:
            return False
        drop_probability = 0.85 if self.malicious else 0.02
        return rng.random() > drop_probability

    def decay_trust(self, rate: float = 0.02) -> None:
        """Age trust slowly back toward neutral (0.5).

        Prevents a node being condemned forever by old behaviour and
        lets the network adapt if a node is repaired or replaced.
        """
        self.trust += rate * (0.5 - self.trust)

    def spend_energy(self, amount: float = 0.01) -> None:
        self.energy = max(0.0, self.energy - amount)


@dataclass
class Network:
    """A field of sensor nodes plus a base station (sink)."""

    nodes: list[Node]
    sink: Node
    radio_range: float = 35.0
    field_size: float = 100.0
    _by_id: dict[int, Node] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self._by_id = {n.node_id: n for n in self.nodes}
        self._by_id[self.sink.node_id] = self.sink

    @classmethod
    def random(
        cls,
        num_nodes: int = 40,
        malicious_fraction: float = 0.2,
        radio_range: float = 35.0,
        field_size: float = 100.0,
        seed: int = 42,
    ) -> "Network":
        rng = random.Random(seed)
        nodes = []
        for i in range(num_nodes):
            nodes.append(
                Node(
                    node_id=i,
                    x=rng.uniform(0, field_size),
                    y=rng.uniform(0, field_size),
                    energy=rng.uniform(0.5, 1.0),
                    malicious=rng.random() < malicious_fraction,
                )
            )
        sink = Node(node_id=-1, x=field_size / 2, y=field_size / 2, energy=1.0)
        sink.trust = 1.0
        return cls(nodes=nodes, sink=sink, radio_range=radio_range,
                   field_size=field_size)

    def get(self, node_id: int) -> Node:
        return self._by_id[node_id]

    def neighbours(self, node: Node) -> list[Node]:
        """Alive nodes (including the sink) within radio range."""
        result = [
            n for n in self.nodes
            if n.node_id != node.node_id
            and n.alive
            and node.distance_to(n) <= self.radio_range
        ]
        if node.distance_to(self.sink) <= self.radio_range:
            result.append(self.sink)
        return result

    def malicious_nodes(self) -> list[Node]:
        return [n for n in self.nodes if n.malicious]
