"""Tests for SystemRouteGuard. Run: python3 -m unittest discover -s tests"""

import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from federated import fedavg, make_client_datasets, run_federated
from metrics import ascii_bar, trust_histogram
from routing import (TRUST_THRESHOLD, compare_protocols, route_packet,
                     select_next_hop)
from wsn import Network, Node


class TestTrust(unittest.TestCase):
    def test_trust_moves_with_observations(self):
        node = Node(node_id=0, x=0, y=0)
        node.observe(True)
        self.assertGreater(node.trust, 0.5)
        for _ in range(10):
            node.observe(False)
        self.assertLess(node.trust, TRUST_THRESHOLD)


class TestRouting(unittest.TestCase):
    def test_low_trust_neighbour_is_avoided(self):
        network = Network.random(num_nodes=30, seed=1)
        source = network.nodes[0]
        for neighbour in network.neighbours(source):
            neighbour.trust = 0.1  # everyone untrusted
        self.assertIsNone(select_next_hop(network, source, {source.node_id}))

    def test_packets_get_delivered_and_malicious_trust_drops(self):
        network = Network.random(num_nodes=40, malicious_fraction=0.2, seed=42)
        rng = random.Random(7)
        delivered = sum(
            route_packet(network, node, rng).delivered
            for _ in range(20) for node in network.nodes
        )
        self.assertGreater(delivered, 0)
        honest = [n.trust for n in network.nodes if not n.malicious]
        malicious = [n.trust for n in network.nodes if n.malicious]
        if malicious:
            self.assertLess(sum(malicious) / len(malicious),
                            sum(honest) / len(honest))


    def test_trust_aware_beats_or_matches_baseline(self):
        results = compare_protocols(num_nodes=40, malicious_fraction=0.25,
                                    rounds=25, seed=42)
        self.assertGreaterEqual(
            results["trust-aware"]["delivery_ratio"],
            results["baseline"]["delivery_ratio"])
        self.assertEqual(len(results["trust-aware"]["history"]), 25)


class TestMetrics(unittest.TestCase):
    def test_ascii_outputs(self):
        self.assertIn("0.500", ascii_bar("x", 0.5))
        network = Network.random(num_nodes=10, seed=5)
        self.assertIn("Trust distribution", trust_histogram(network.nodes))


class TestFederated(unittest.TestCase):
    def test_fedavg_weights_by_dataset_size(self):
        import numpy as np

        weights, bias = fedavg([
            (np.array([0.0, 0.0]), 0.0, 10),
            (np.array([2.0, 4.0]), 2.0, 30),
        ])
        self.assertAlmostEqual(weights[0], 1.5)
        self.assertAlmostEqual(bias, 1.5)

    def test_federated_training_learns(self):
        network = Network.random(num_nodes=40, malicious_fraction=0.25, seed=42)
        # Warm up trust/observation stats first, as in the demo.
        rng = random.Random(7)
        for _ in range(15):
            for node in network.nodes:
                route_packet(network, node, rng)
        clients = make_client_datasets(network)
        self.assertTrue(clients)
        result = run_federated(network, rounds=6, clients_per_round=8)
        self.assertGreaterEqual(result["accuracy_history"][-1], 0.8)


if __name__ == "__main__":
    unittest.main()
