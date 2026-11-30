#!/usr/bin/env python3
"""B2 stage 1: exhaustive proxy front + NSGA-II, then select diverse policies."""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

from b2_common import BLOCKS, block_stats, int_to_bits, pareto_front, proxy, select_candidates

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments" / "opt" / "b2"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    stats = block_stats(ROOT / "models" / "baseline" / "billetes_yolov8n.onnx")
    points = []
    for value in range(2 ** len(BLOCKS)):
        bits = int_to_bits(value)
        p = proxy(bits, stats)
        p["bits"] = bits
        p["policy_int"] = value
        points.append(p)

    exhaustive = pareto_front(points)

    # NSGA-II on the same cheap proxy.
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import Problem
    from pymoo.optimize import minimize

    class B2Problem(Problem):
        def __init__(self):
            super().__init__(n_var=len(BLOCKS), n_obj=2, xl=0, xu=1, vtype=int)

        def _evaluate(self, X, out, *args, **kwargs):
            F = np.zeros((len(X), 2))
            for i, x in enumerate(X):
                bits = [int(round(v)) for v in x]
                p = proxy(bits, stats)
                F[i] = [p["latency_ms"], p["size_mb"]]
            out["F"] = F

    res = minimize(
        B2Problem(),
        NSGA2(pop_size=40),
        ("n_gen", 30),
        seed=42,
        verbose=False,
    )
    nsga_points = []
    if res.X is not None:
        for x in np.atleast_2d(res.X):
            bits = [int(round(v)) for v in x]
            p = proxy(bits, stats)
            p["bits"] = bits
            p["policy_int"] = sum(b << (len(BLOCKS) - 1 - i) for i, b in enumerate(bits))
            nsga_points.append(p)
    nsga_front = pareto_front(nsga_points)

    exhaustive_keys = {tuple(p["bits"]) for p in exhaustive}
    nsga_keys = {tuple(p["bits"]) for p in nsga_front}
    candidates = select_candidates(exhaustive, k=14)

    out = {
        "blocks": BLOCKS,
        "stats": stats,
        "proxy_baselines": {
            "all_int8": proxy([1] * len(BLOCKS), stats),
            "all_fp32": proxy([0] * len(BLOCKS), stats),
        },
        "exhaustive_front": exhaustive,
        "nsga_front": nsga_front,
        "nsga_covered": len(exhaustive_keys & nsga_keys),
        "nsga_front_size": len(nsga_front),
        "exhaustive_front_size": len(exhaustive),
        "candidates": [
            {
                "bits": bits,
                "policy_int": sum(b << (len(BLOCKS) - 1 - i) for i, b in enumerate(bits)),
                **proxy(bits, stats),
            }
            for bits in candidates
        ],
    }
    (OUT / "search.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({
        "exhaustive_front_size": len(exhaustive),
        "nsga_front_size": len(nsga_front),
        "nsga_covered": len(exhaustive_keys & nsga_keys),
        "candidates": out["candidates"],
    }, indent=2))


if __name__ == "__main__":
    main()
