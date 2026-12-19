"""Federated learning of a malicious-node detector (FedAvg).

Each sensor node (client) holds local observations of its neighbours:
features describing forwarding behaviour, labelled honest/malicious.
Raw observations never leave the node. Instead, every client trains a
small logistic-regression model locally and only the model weights are
sent to the base station, which averages them (FedAvg, weighted by
local dataset size) and broadcasts the global model back.

Implementation notes
--------------------
* If PyTorch is installed, local training uses torch autograd.
* Otherwise a NumPy implementation of the same model is used, so the
  demo runs anywhere with only NumPy available.
* ``build_edge_index`` shows how the WSN topology maps to a graph for
  PyTorch Geometric; the import is guarded and optional.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

from wsn import Network

try:  # optional: enables the torch training path
    import torch

    HAS_TORCH = True
except ImportError:  # pragma: no cover - depends on environment
    torch = None
    HAS_TORCH = False

FEATURE_NAMES = [
    "forward_ratio",      # fraction of observed packets forwarded
    "drop_rate",          # fraction dropped
    "trust_score",        # current EMA trust
    "energy_level",       # residual battery
    "neighbour_count",    # connectivity (normalised)
    "distance_to_sink",   # normalised
]


@dataclass
class ClientData:
    node_id: int
    features: np.ndarray  # (n_samples, n_features)
    labels: np.ndarray    # (n_samples,) 1 = malicious, 0 = honest


def _node_features(network: Network, node, rng: random.Random) -> list[float]:
    """Behavioural features for one node, with observation noise."""
    total = node.packets_forwarded + node.packets_dropped
    if total:
        forward_ratio = node.packets_forwarded / total
    else:  # no observations yet: fall back to behaviour prior + noise
        forward_ratio = 0.15 if node.malicious else 0.95
    forward_ratio = float(np.clip(forward_ratio + rng.gauss(0, 0.05), 0, 1))
    return [
        forward_ratio,
        1.0 - forward_ratio,
        float(np.clip(node.trust + rng.gauss(0, 0.03), 0, 1)),
        node.energy,
        min(len(network.neighbours(node)) / 10.0, 1.0),
        node.distance_to(network.sink) / (network.field_size * 1.5),
    ]


def make_client_datasets(network: Network, samples_per_client: int = 24,
                         seed: int = 3) -> list[ClientData]:
    """Split neighbour observations into per-node (non-IID) datasets.

    Each client only observes nodes within its radio range, mirroring
    the real constraint that a sensor cannot see the whole network.
    """
    rng = random.Random(seed)
    clients = []
    for node in network.nodes:
        neighbours = [n for n in network.neighbours(node)
                      if n.node_id != network.sink.node_id]
        if not neighbours:
            continue
        rows, labels = [], []
        for _ in range(samples_per_client):
            target = rng.choice(neighbours)
            rows.append(_node_features(network, target, rng))
            labels.append(1 if target.malicious else 0)
        clients.append(ClientData(node.node_id, np.array(rows), np.array(labels)))
    return clients


# --------------------------------------------------------------------------
# Local training: logistic regression, torch if available else NumPy.
# Weights are exchanged as a plain dict of NumPy arrays either way.
# --------------------------------------------------------------------------

def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def train_local_numpy(features, labels, weights, bias,
                      epochs: int = 30, lr: float = 0.5):
    w, b = weights.copy(), float(bias)
    n = len(labels)
    for _ in range(epochs):
        preds = _sigmoid(features @ w + b)
        error = preds - labels
        w -= lr * (features.T @ error) / n
        b -= lr * error.mean()
    return w, b


def train_local_torch(features, labels, weights, bias,
                      epochs: int = 30, lr: float = 0.5):
    x = torch.tensor(features, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.float32)
    w = torch.tensor(weights, dtype=torch.float32, requires_grad=True)
    b = torch.tensor(float(bias), dtype=torch.float32, requires_grad=True)
    optimiser = torch.optim.SGD([w, b], lr=lr)
    loss_fn = torch.nn.BCELoss()
    for _ in range(epochs):
        optimiser.zero_grad()
        loss = loss_fn(torch.sigmoid(x @ w + b), y)
        loss.backward()
        optimiser.step()
    return w.detach().numpy(), float(b.detach())


def train_local(client: ClientData, weights, bias, epochs: int = 30):
    if HAS_TORCH:
        return train_local_torch(client.features, client.labels,
                                 weights, bias, epochs)
    return train_local_numpy(client.features, client.labels,
                             weights, bias, epochs)


def fedavg(updates: list[tuple[np.ndarray, float, int]]):
    """Weighted average of (weights, bias, num_samples) client updates."""
    total = sum(n for _, _, n in updates)
    weights = sum(w * n for w, _, n in updates) / total
    bias = sum(b * n for _, b, n in updates) / total
    return weights, bias


def accuracy(weights, bias, features, labels) -> float:
    preds = (_sigmoid(features @ weights + bias) >= 0.5).astype(int)
    return float((preds == labels).mean())


def run_federated(network: Network, rounds: int = 8,
                  clients_per_round: int = 10, seed: int = 11) -> dict:
    """Run FedAvg rounds; return per-round global accuracy history."""
    rng = random.Random(seed)
    clients = make_client_datasets(network, seed=seed)
    all_x = np.vstack([c.features for c in clients])
    all_y = np.concatenate([c.labels for c in clients])

    weights = np.zeros(len(FEATURE_NAMES))
    bias = 0.0
    history = []
    metrics_rows = []
    for round_no in range(1, rounds + 1):
        selected = rng.sample(clients, min(clients_per_round, len(clients)))
        updates = []
        for client in selected:
            w, b = train_local(client, weights, bias)
            updates.append((w, b, len(client.labels)))
        weights, bias = fedavg(updates)
        acc = accuracy(weights, bias, all_x, all_y)
        history.append(acc)
        metrics_rows.append({
            "round": round_no,
            "clients": len(selected),
            "global_accuracy": round(acc, 4),
            "backend": "pytorch" if HAS_TORCH else "numpy",
        })
        print(f"  round {round_no}: {len(selected)} clients, "
              f"global accuracy {acc:.3f}")
    return {"weights": weights, "bias": bias, "accuracy_history": history,
            "metrics_rows": metrics_rows,
            "backend": "pytorch" if HAS_TORCH else "numpy"}


def build_edge_index(network: Network):
    """WSN topology as a graph edge index for PyTorch Geometric.

    Returns a ``torch.LongTensor`` of shape (2, num_edges) when torch
    is available, otherwise a NumPy array of the same shape. Nodes are
    indexed 0..n-1 in ``network.nodes`` order; edges connect nodes
    within radio range (both directions). A GNN (e.g. GCNConv from
    torch_geometric) can consume this directly with node features
    from ``_node_features``.
    """
    index = {n.node_id: i for i, n in enumerate(network.nodes)}
    edges = []
    for node in network.nodes:
        for neighbour in network.neighbours(node):
            if neighbour.node_id in index:
                edges.append((index[node.node_id], index[neighbour.node_id]))
    array = np.array(edges, dtype=np.int64).T if edges else np.empty((2, 0), dtype=np.int64)
    if HAS_TORCH:
        return torch.tensor(array, dtype=torch.long)
    return array
