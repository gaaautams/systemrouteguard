"""Metrics collection, CSV export, and text visualisation."""

from __future__ import annotations

import csv
import os


def write_csv(path: str, rows: list[dict]) -> str:
    """Write a list of dict rows to ``path`` as CSV; return the path."""
    if not rows:
        raise ValueError("no rows to write")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def ascii_bar(label: str, value: float, max_value: float = 1.0,
              width: int = 40) -> str:
    """One labelled horizontal bar, e.g. for delivery-ratio comparison."""
    filled = int(round(width * max(0.0, min(value, max_value)) / max_value))
    return f"{label:<28} |{'#' * filled}{'.' * (width - filled)}| {value:.3f}"


def trust_histogram(nodes, bins: int = 10) -> str:
    """ASCII histogram of node trust scores, split honest vs malicious."""
    lines = ["Trust distribution (H = honest, M = malicious)"]
    for b in range(bins):
        low, high = b / bins, (b + 1) / bins
        honest = sum(1 for n in nodes
                     if not n.malicious and low <= n.trust < high)
        malicious = sum(1 for n in nodes
                        if n.malicious and low <= n.trust < high)
        if b == bins - 1:  # include trust == 1.0 in the last bin
            honest += sum(1 for n in nodes
                          if not n.malicious and n.trust == 1.0)
            malicious += sum(1 for n in nodes
                             if n.malicious and n.trust == 1.0)
        lines.append(f"  {low:.1f}-{high:.1f} | {'H' * honest}{'M' * malicious}")
    return "\n".join(lines)
