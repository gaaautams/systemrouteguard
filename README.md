# SystemRouteGuard

**Trust-aware routing and federated graph learning for wireless sensor networks (WSNs).**

SystemRouteGuard is a research prototype that combines two ideas for securing
wireless sensor networks against malicious (packet-dropping) nodes:

1. **Trust-aware routing** — every node maintains a trust score for its
   neighbours based on observed forwarding behaviour. Routing decisions score
   candidate next hops on trust, residual energy, and progress toward the
   sink, and exclude neighbours whose trust falls below a threshold. Packets
   are steered around nodes that have been caught dropping traffic.
2. **Federated malicious-node detection** — nodes train a small
   logistic-regression detector on their *local* neighbour observations and
   share only model weights. A base station aggregates the updates with
   **FedAvg** (weighted by local dataset size) and broadcasts the global
   model back. Raw observations never leave the node, which matters in WSNs
   where bandwidth and privacy are both constrained.

The WSN topology is also exposed as a graph edge index
(`build_edge_index` in `federated.py`), so the same simulation can feed a
graph neural network (e.g. a GCN in PyTorch Geometric) for node
classification — the "federated graph learning" direction of the project.

> **Honest note:** this is a recreation of the original Nov 2026 project,
> rebuilt as a clean research prototype / simulation. It is not production
> firmware, and the numbers printed by the demo come from the built-in
> simulation with the chosen seed — they are illustrative, not benchmark
> claims about real deployments.

## Architecture

```mermaid
flowchart TD
    subgraph Simulation["WSN simulation (wsn.py)"]
        N[Sensor nodes<br/>position · energy · behaviour]
        S[Base station / sink]
    end
    subgraph Routing["Trust-aware routing (routing.py)"]
        T[Trust scores<br/>EMA updates + decay]
        R[Next-hop scoring<br/>trust · energy · progress]
        B[Baseline greedy routing<br/>comparison protocol]
    end
    subgraph Federated["Federated learning (federated.py)"]
        C[Local training per node<br/>PyTorch or NumPy fallback]
        A[FedAvg aggregation<br/>at base station]
        G[Graph edge index<br/>PyTorch Geometric ready]
    end
    N --> T --> R --> S
    N --> B --> S
    N --> C --> A --> C
    N --> G
```

```
systemrouteguard/
├── main.py            # CLI demo: routing comparison + federated rounds
├── wsn.py             # Node / Network simulation, trust model, energy
├── routing.py         # Trust-aware routing + baseline + comparison
├── federated.py       # FedAvg loop, local training, graph edge index
├── metrics.py         # CSV export, ASCII bars, trust histogram
├── requirements.txt   # numpy required; torch / torch-geometric optional
└── tests/
    └── test_systemrouteguard.py
```

## How it works

### Trust model (`wsn.py`)
- Each node starts with a neutral trust score of 0.5.
- Observed forwarding outcomes update trust with an exponential moving
  average: `trust ← (1 − α)·trust + α·outcome`, α = 0.3.
- Trust decays slowly back toward neutral each round, so old behaviour is
  gradually forgiven and repaired nodes can rejoin.
- Malicious nodes drop ~85% of packets they should forward; honest nodes
  drop ~2% (channel loss). Nodes spend energy per transmission and die at
  zero battery.

### Routing (`routing.py`)
- **Trust-aware:** neighbours below trust 0.35 are excluded; the rest are
  scored `0.5·trust + 0.2·energy + 0.3·progress-to-sink` and the best
  scoring neighbour that moves the packet closer to the sink is chosen.
- **Baseline:** classic greedy geographic routing (closest-to-sink
  neighbour, trust ignored) — included so the demo can compare delivery
  ratios on identical networks.

### Federated learning (`federated.py`)
- Features per observed neighbour: forward ratio, drop rate, trust score,
  energy level, neighbour count, distance to sink. Label: malicious or not.
- Each client (node) only sees neighbours within radio range — datasets are
  naturally non-IID, as in a real deployment.
- Per round, a subset of clients trains locally (logistic regression,
  30 epochs), the server FedAvg-aggregates, and global accuracy on all
  observations is reported.
- Local training uses **PyTorch** when installed and an equivalent
  **NumPy** implementation otherwise, so the demo runs anywhere.

## Setup

```bash
cd systemrouteguard
pip install -r requirements.txt   # numpy only; torch optional
```

## Usage

```bash
python3 main.py                                    # default demo
python3 main.py --nodes 80 --malicious-ratio 0.3   # bigger, nastier network
python3 main.py --rounds 50 --fed-rounds 12        # longer simulation
python3 main.py --seed 7 --csv results/            # export metrics CSVs
python3 main.py --help                             # all options
```

The demo prints the baseline-vs-trust-aware delivery comparison, an example
route, an ASCII trust histogram (honest vs malicious), nodes excluded by the
trust threshold, and per-round federated accuracy. With `--csv DIR` it also
writes `routing_metrics.csv` and `federated_metrics.csv` for plotting.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

Covers trust updates, low-trust avoidance, trust-aware vs baseline delivery,
FedAvg weighting, metrics rendering, and end-to-end federated learning.

## Tech stack

Python · PyTorch (optional) · PyTorch Geometric (optional, graph export) ·
NumPy · federated learning (FedAvg)

## Possible extensions

- GCN node classifier over the exported edge index, trained federatedly
- Secure aggregation / differential privacy on client updates
- Energy-aware cluster-head election combined with trust scores
- Attack models beyond packet dropping (selective forwarding, sinkhole,
  Sybil) and trust models that resist on-off behaviour
