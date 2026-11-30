"""How much of the error is the luck of the panel draw?

    python -m cflight_toy.robustness [n_draws]

Keeps the world and the campaign fixed, re-draws the Barb-like panel and the
Landscape sample, re-runs the whole method each time and records its error
against truth. Writes data/robustness.csv (errors in reach points).
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pandas as pd

from . import methodology as M
from . import observe, world
from .truth import Truth

DATA = Path(__file__).resolve().parent.parent / "data"
RULES = ["rule_add_up", "rule_independence", "rule_independence_in_segments", "rule_overlap_model"]


def main(n_draws: int = 20) -> None:
    w = world.simulate()
    truth_table = observe.truth_table(w)
    truth = Truth(truth_table)
    t = truth.reach()
    rows = []
    for draw in range(1, n_draws + 1):
        with tempfile.TemporaryDirectory() as tmp:
            observe.write_inputs(w, truth_table, Path(tmp), seed=1000 + draw)
            inp = M.load_inputs(Path(tmp))
        res = M.run(inp, M.calibrate(inp))
        for a, name in enumerate(M.AUDIENCES):
            u = truth.universe[a]
            row = {"draw": draw, "audience": name,
                   "linear": 100 * (res.linear_reach[a] - t["linear"][a] / u),
                   "bvod": 100 * (res.reach_bvod[a] - t["bvod"][a]) / u}
            row |= {r: 100 * (res.ladder.iloc[a, i] - t["total"][a]) / u
                    for i, r in enumerate(RULES)}
            rows.append(row)
        print(f"draw {draw}/{n_draws}", flush=True)
    pd.DataFrame(rows).round(3).to_csv(DATA / "robustness.csv", index=False)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20)
