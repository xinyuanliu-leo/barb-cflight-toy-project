"""What the measurement system is allowed to see.

Takes the ground-truth `World` and writes two things:

* `data/inputs/` - the feeds a CFlight-style process works from: a Barb-like
  people panel, a Landscape-like survey and aggregated broadcaster BVOD feeds.
  No file here links a BVOD account to a person outside the panel.
* `data/truth/`  - person-level ground truth, used only to mark the homework.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .world import World

SERVICE_COL = {"ITVX": "itvx", "Channel 4": "c4", "Sky VOD": "sky_vod"}
AGE_GROUPS_KNOWN = list(C.BVOD_TARGETING_SKEW)


def audience_masks(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Traded-audience membership for any table with age / grade / houseperson."""
    adult = (df["age"] >= 16).to_numpy()
    return {
        "Adults 16+": adult,
        "Adults 16-34": adult & (df["age"] <= 34).to_numpy(),
        "ABC1 Adults": adult & (df["social_grade"] == "ABC1").to_numpy(),
        "Housepersons with Children": (df["is_houseperson"] & df["hh_has_children"]).to_numpy(),
    }


def dates() -> np.ndarray:
    return pd.date_range(C.CAMPAIGN_START, periods=C.N_DAYS).strftime("%Y-%m-%d").to_numpy()


def _post_stratify(sample: pd.DataFrame, population: pd.DataFrame) -> np.ndarray:
    """Weight a sample to population totals by age band x sex x social grade."""
    keys = ["age_band", "sex", "social_grade"]
    pop = population.groupby(keys).size().rename("N")
    n = sample.groupby(keys).size().rename("n")
    w = sample[keys].join(pop, on=keys).join(n, on=keys)
    return (w["N"] / w["n"]).to_numpy()


def truth_table(world: World) -> pd.DataFrame:
    p, s = world.persons, world.sessions
    n = len(p)
    out = p[["person_id", "hh_id", "age", "age_band", "sex", "social_grade", "region",
             "is_houseperson", "hh_has_children"]].copy()

    active = world.accounts[world.accounts["n_sessions"] > 0]
    for svc, col in SERVICE_COL.items():
        hh_has = np.zeros(len(world.households), bool)
        hh_has[active.loc[active["service"] == svc, "hh_id"]] = True
        out[f"hh_uses_{col}"] = hh_has[p["hh_id"].to_numpy()]

    out["linear_exposures"] = np.bincount(world.lin_person, minlength=n)
    first = np.full(n, C.N_DAYS + 1)
    np.minimum.at(first, world.lin_person, world.spots["day"].to_numpy()[world.lin_spot] + 1)
    out["first_day_linear"] = np.where(first > C.N_DAYS, 0, first)

    imp = s["impression"].to_numpy()[world.view_session]
    svc_of_view = s["service"].to_numpy()[world.view_session]
    for svc, col in SERVICE_COL.items():
        m = imp & (svc_of_view == svc)
        out[f"{col}_exposures"] = np.bincount(world.view_person[m], minlength=n)
    first = np.full(n, C.N_DAYS + 1)
    np.minimum.at(first, world.view_person[imp], s["day"].to_numpy()[world.view_session[imp]] + 1)
    out["first_day_bvod"] = np.where(first > C.N_DAYS, 0, first)
    return out


def write_truth(world: World, root: Path) -> pd.DataFrame:
    """Person-level ground truth: who really saw what."""
    (root / "truth").mkdir(parents=True, exist_ok=True)
    truth = truth_table(world)
    truth.to_csv(root / "truth" / "population_individuals.csv.gz", index=False,
                 compression={"method": "gzip", "mtime": 0})  # byte-identical on re-run
    return truth


def write_inputs(world: World, truth: pd.DataFrame, root: Path, seed: int = C.SEED + 1) -> None:
    """Everything the method may use. `seed` picks the panel and survey samples."""
    rng = np.random.default_rng(seed)
    day_str = dates()
    d_barb, d_bcast, d_land = (root / "inputs" / "barb", root / "inputs" / "broadcasters",
                               root / "inputs" / "landscape")
    for d in (d_barb, d_bcast, d_land):
        d.mkdir(parents=True, exist_ok=True)

    p, hh, s = world.persons, world.households, world.sessions

    # ---- Barb: universes (what the Establishment Survey provides) ----------
    masks = audience_masks(p)
    pd.DataFrame({
        "audience": list(masks),
        "universe": [int(m.sum()) for m in masks.values()],
        "uk_equivalent_000s": [int(m.sum()) * C.SCALE // 1000 for m in masks.values()],
    }).to_csv(d_barb / "universes.csv", index=False)

    # ---- Barb: the people panel -------------------------------------------
    in_panel = np.zeros(len(hh), bool)
    in_panel[rng.choice(len(hh), C.PANEL_HOUSEHOLDS, replace=False)] = True
    pm = in_panel[p["hh_id"].to_numpy()]
    panel_p = p.loc[pm, ["person_id", "hh_id", "age", "age_band", "sex", "social_grade",
                         "is_houseperson", "hh_has_children"]].copy()
    panel_p["weight"] = _post_stratify(panel_p, p).round(4)
    panel_p.to_csv(d_barb / "panel_individuals.csv", index=False)
    hh.loc[in_panel, ["hh_id", "region", "hh_size", "n_adults", "n_children", "social_grade",
                      "connected_tv", "pay_tv"]].to_csv(d_barb / "panel_households.csv", index=False)

    keep = pm[world.lin_person]
    pd.DataFrame({
        "person_id": world.lin_person[keep],
        "spot_id": world.spots["spot_id"].to_numpy()[world.lin_spot[keep]],
    }).sort_values(["person_id", "spot_id"]).to_csv(
        d_barb / "panel_linear_spot_viewing.csv", index=False)

    # Every BVOD session viewed in a panel home during the campaign window,
    # one row per person in the room. Barb sees the viewing, not which ad ran.
    vs = world.view_session
    keep = in_panel[s["hh_id"].to_numpy()[vs]]
    pd.DataFrame({
        "session_id": vs[keep],
        "date": day_str[s["day"].to_numpy()[vs[keep]]],
        "service": s["service"].to_numpy()[vs[keep]],
        "device_type": s["device"].to_numpy()[vs[keep]],
        "account_holder_person_id": s["holder"].to_numpy()[vs[keep]],
        "viewer_person_id": world.view_person[keep],
    }).to_csv(d_barb / "panel_bvod_viewing.csv", index=False)

    # ---- Broadcasters: linear as-run log ----------------------------------
    sp = world.spots
    hour = sp["hour"].to_numpy()
    pd.DataFrame({
        "spot_id": sp["spot_id"], "date": day_str[sp["day"].to_numpy()],
        "time": [f"{int(h):02d}:{int(h % 1 * 60):02d}" for h in hour],  # 24:xx = after midnight
        "daypart": sp["daypart"], "channel": sp["channel"],
        "sales_house": sp["sales_house"], "clock_number": sp["clock_number"],
    }).to_csv(d_bcast / "linear_spot_schedule.csv", index=False)

    # ---- Broadcasters: BVOD census feeds (aggregated; no person IDs) ------
    imp = s[s["impression"]]
    house = {k: v["sales_house"] for k, v in C.SERVICES.items()}
    (pd.DataFrame({
        "service": imp["service"], "sales_house": imp["service"].map(house),
        "date": day_str[imp["day"].to_numpy()],
        "device_type": np.where(imp["device_unknown"], "unknown", imp["device"]),
        "account_holder_age_group": np.where(imp["age_unknown"], "unknown",
                                             imp["holder_age_group"]),
        "clock_number": imp["clock_number"],
    }).value_counts().rename("impressions").reset_index()
     .sort_values(["service", "date", "device_type", "account_holder_age_group", "clock_number"])
     .to_csv(d_bcast / "bvod_daily_impressions.csv", index=False))

    acc = world.accounts
    (acc[acc["n_sessions"] > 0].groupby("service").size().rename("active_accounts_28d")
     .reset_index().assign(sales_house=lambda d: d["service"].map(house))
     .to_csv(d_bcast / "bvod_account_universe.csv", index=False))

    rows = []
    for svc in C.SERVICES:
        g = imp[imp["service"] == svc]
        a, d = g["account"].to_numpy(), g["day"].to_numpy()
        for day in range(C.N_DAYS):
            per_account = np.bincount(a[d <= day])
            freq = np.bincount(np.minimum(per_account[per_account > 0], 10), minlength=11)[1:]
            rows += [(svc, day_str[day], f + 1, int(c)) for f, c in enumerate(freq)]
    pd.DataFrame(rows, columns=["service", "date", "frequency", "accounts_cumulative"]).to_csv(
        d_bcast / "bvod_account_cumulative_frequency.csv", index=False)

    # ---- Landscape survey: who can be reached by which service ------------
    adults = truth[truth["age"] >= 16]
    resp = adults.sample(C.LANDSCAPE_RESPONDENTS, random_state=seed)
    out = resp[["age", "age_band", "sex", "social_grade", "region", "is_houseperson",
                "hh_has_children"] + [f"hh_uses_{c}" for c in SERVICE_COL.values()]].copy()
    out.insert(0, "respondent_id", np.arange(1, len(out) + 1))
    out["weight"] = _post_stratify(resp, adults).round(4)
    out.to_csv(d_land / "landscape_survey.csv", index=False)
