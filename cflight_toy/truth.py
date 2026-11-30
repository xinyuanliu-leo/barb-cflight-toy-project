"""The answer key: what really happened, read from `data/truth/`.

Only the walkthrough and the robustness check import this. The methodology
never does.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .methodology import AUDIENCES, N_SEG, SERVICES, segment_index
from .observe import SERVICE_COL, audience_masks


class Truth:
    def __init__(self, root: Path | pd.DataFrame):
        t = root if isinstance(root, pd.DataFrame) else pd.read_csv(
            root / "truth" / "population_individuals.csv.gz")
        self.table = t
        self.mask = np.column_stack([audience_masks(t)[a] for a in AUDIENCES])
        self.universe = self.mask.sum(0)
        self.segment = segment_index(*(t[f"hh_uses_{c}"] for c in SERVICE_COL.values()))
        self.linear = t["linear_exposures"].to_numpy()
        self.bvod = np.column_stack([t[f"{SERVICE_COL[s]}_exposures"] for s in SERVICES])
        self.first_linear = t["first_day_linear"].to_numpy()
        self.first_bvod = t["first_day_bvod"].to_numpy()

    def people(self, flag: np.ndarray) -> np.ndarray:
        """People per audience for whom `flag` is true."""
        return (self.mask & flag[:, None]).sum(0)

    def total(self, values: np.ndarray) -> np.ndarray:
        """Sum of a per-person quantity, per audience."""
        return self.mask.T @ values

    def segment_universe(self) -> np.ndarray:
        return np.array([np.bincount(self.segment[self.mask[:, a]], minlength=N_SEG)
                         for a in range(len(AUDIENCES))]).T

    def reach(self, through_day: int | None = None) -> dict[str, np.ndarray]:
        """People reached per audience: linear, BVOD (any service) and in total."""
        if through_day is None:
            lin, vod = self.linear > 0, self.bvod.sum(1) > 0
        else:
            lin = (self.first_linear > 0) & (self.first_linear <= through_day)
            vod = (self.first_bvod > 0) & (self.first_bvod <= through_day)
        return {"linear": self.people(lin), "bvod": self.people(vod),
                "total": self.people(lin | vod)}

    def frequency(self, audience: int, max_freq: int = 10) -> np.ndarray:
        """Share of the audience with exactly 0..max_freq-1 contacts, then max_freq+."""
        n = (self.linear + self.bvod.sum(1))[self.mask[:, audience]]
        return np.bincount(np.minimum(n, max_freq), minlength=max_freq + 1) / n.size
