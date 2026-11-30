"""A toy version of the CFlight calculation, step by step.

Everything here reads `data/inputs/` only. It follows the six published steps
(clean -> impressions to impacts -> segment universes -> per-service reach via
NBD -> de-duplicate across services -> frequency). The real models are RSMB's
and are not public; where the public description stops, this file makes the
simplest defensible choice and says so in the docstring.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import brentq
from scipy.stats import nbinom

from . import config as C
from .observe import SERVICE_COL, audience_masks

SERVICES = list(C.SERVICES)
SHORT = {"ITVX": "ITVX", "Channel 4": "C4", "Sky VOD": "Sky"}
DEVICES = C.DEVICES
AGE_GROUPS = list(C.BVOD_TARGETING_SKEW)
AUDIENCES = C.AUDIENCES
N_SEG = 8  # 2^3 combinations of household access to the three services
PLATFORMS = ["Linear"] + [SHORT[s] for s in SERVICES]
PAIRS = list(combinations(range(len(PLATFORMS)), 2))


def segment_index(itvx, c4, sky) -> np.ndarray:
    return np.asarray(itvx, int) * 4 + np.asarray(c4, int) * 2 + np.asarray(sky, int)


def segment_label(g: int) -> str:
    has = [SHORT[s] for s, bit in zip(SERVICES, (4, 2, 1)) if g & bit]
    return " + ".join(has) if has else "No BVOD"


SEGMENTS = [segment_label(g) for g in range(N_SEG)]
SEG_HAS = np.array([[bool(g & bit) for bit in (4, 2, 1)] for g in range(N_SEG)])  # [g, service]


# ------------------------------------------------------------------ inputs --
@dataclass
class Inputs:
    universes: pd.Series  # audience -> people
    dates: np.ndarray
    panel: pd.DataFrame  # one row per panel member, with weight and segment
    panel_aud: np.ndarray  # [person, audience] membership
    lin: sparse.csr_matrix  # [panel person, spot] viewed
    spot_day: np.ndarray  # day number (1..N) of each spot
    spots: pd.DataFrame
    sessions: pd.DataFrame  # panel BVOD sessions (one row each)
    views: pd.DataFrame  # panel BVOD viewing (one row per viewer)
    impressions: pd.DataFrame
    account_universe: pd.Series
    account_freq: pd.DataFrame
    landscape: pd.DataFrame


def load_inputs(root: Path) -> Inputs:
    barb, bc = root / "inputs" / "barb", root / "inputs" / "broadcasters"
    universes = pd.read_csv(barb / "universes.csv").set_index("audience")["universe"]
    panel = pd.read_csv(barb / "panel_individuals.csv")
    spots = pd.read_csv(bc / "linear_spot_schedule.csv")
    dates = np.sort(pd.read_csv(bc / "bvod_daily_impressions.csv")["date"].unique())
    day_of = {d: i + 1 for i, d in enumerate(dates)}

    row = pd.Series(np.arange(len(panel)), index=panel["person_id"])
    lv = pd.read_csv(barb / "panel_linear_spot_viewing.csv")
    col = pd.Series(np.arange(len(spots)), index=spots["spot_id"])
    lin = sparse.csr_matrix(
        (np.ones(len(lv), np.float32), (row[lv["person_id"]].to_numpy(), col[lv["spot_id"]].to_numpy())),
        shape=(len(panel), len(spots)))

    views = pd.read_csv(barb / "panel_bvod_viewing.csv")
    age = panel.set_index("person_id")["age"]
    hh_of = panel.set_index("person_id")["hh_id"]
    sessions = views.drop_duplicates("session_id").drop(columns="viewer_person_id").copy()
    sessions["holder_age_group"] = pd.cut(
        age[sessions["account_holder_person_id"]].to_numpy(), [15, 34, 54, 200], labels=AGE_GROUPS)
    sessions["hh_id"] = hh_of[sessions["account_holder_person_id"]].to_numpy()

    # A panel home "has" a service if anyone there used it in the window.
    for svc, c in SERVICE_COL.items():
        homes = sessions.loc[sessions["service"] == svc, "hh_id"].unique()
        panel[f"hh_uses_{c}"] = panel["hh_id"].isin(homes)
    panel["segment"] = segment_index(*(panel[f"hh_uses_{c}"] for c in SERVICE_COL.values()))
    panel_aud = np.column_stack([audience_masks(panel)[a] for a in AUDIENCES])

    return Inputs(
        universes=universes, dates=dates, panel=panel, panel_aud=panel_aud, lin=lin,
        spot_day=spots["date"].map(day_of).to_numpy(), spots=spots, sessions=sessions,
        views=views, impressions=pd.read_csv(bc / "bvod_daily_impressions.csv"),
        account_universe=pd.read_csv(bc / "bvod_account_universe.csv").set_index("service")[
            "active_accounts_28d"],
        account_freq=pd.read_csv(bc / "bvod_account_cumulative_frequency.csv"),
        landscape=pd.read_csv(root / "inputs" / "landscape" / "landscape_survey.csv"))


# ---------------------------------------------------- step 1: data cleaning --
def clean_impressions(inp: Inputs) -> np.ndarray:
    """Fill in missing device / account-age classifications.

    Returns impressions as a cube [service, day, device, holder age group].
    CFlight uses a machine-learning classifier here. The toy spreads each
    service's unclassified impressions in proportion to its classified ones,
    which is the right answer when classifications are missing at random.
    """
    df = inp.impressions
    cube = np.zeros((len(SERVICES), len(inp.dates), len(DEVICES), len(AGE_GROUPS)))
    def code(col, cats):  # -1 = unknown / missing
        return df[col].map({c: i for i, c in enumerate(cats)}).fillna(-1).astype(int).to_numpy()

    s, t = code("service", SERVICES), code("date", list(inp.dates))
    d, h = code("device_type", DEVICES), code("account_holder_age_group", AGE_GROUPS)
    n = df["impressions"].to_numpy(float)

    ok = (d >= 0) & (h >= 0)
    np.add.at(cube, (s[ok], t[ok], d[ok], h[ok]), n[ok])
    joint = cube.sum(1)  # [service, device, age] classified profile
    out = cube.copy()
    for i in np.flatnonzero(~ok):
        if d[i] < 0 and h[i] < 0:
            share = joint[s[i]] / joint[s[i]].sum()
            out[s[i], t[i]] += n[i] * share
        elif d[i] < 0:
            share = joint[s[i], :, h[i]] / joint[s[i], :, h[i]].sum()
            out[s[i], t[i], :, h[i]] += n[i] * share
        else:
            share = joint[s[i], d[i], :] / joint[s[i], d[i], :].sum()
            out[s[i], t[i], d[i], :] += n[i] * share
    return out


# ------------------------------------------- step 2: impressions to impacts --
def vpv_factors(inp: Inputs, shrink: float = 20.0) -> np.ndarray:
    """Viewers-per-view from the panel: [service, device, holder age, audience, segment].

    For every BVOD session in a panel home, count the people in the room who
    belong to each audience. Averaged over sessions that is the VPV factor:
    the number of audience impacts one impression is worth. Splitting the
    viewers by their home's access segment (last axis) also tells us *where*
    the impacts land, which step 3 needs. Thin cells are shrunk towards the
    service x device average.
    """
    ses, views, panel = inp.sessions, inp.views, inp.panel
    key = ses.set_index("session_id")
    s = pd.Categorical(key["service"], SERVICES).codes
    d = pd.Categorical(key["device_type"], DEVICES).codes
    h = key["holder_age_group"].cat.codes.to_numpy()
    n_sess = np.zeros((len(SERVICES), len(DEVICES), len(AGE_GROUPS)))
    np.add.at(n_sess, (s, d, h), 1)

    pos = pd.Series(np.arange(len(key)), index=key.index)[views["session_id"]].to_numpy()
    prow = pd.Series(np.arange(len(panel)), index=panel["person_id"])[
        views["viewer_person_id"]].to_numpy()
    seg = panel["segment"].to_numpy()[prow]
    count = np.zeros(n_sess.shape + (len(AUDIENCES), N_SEG))
    for a in range(len(AUDIENCES)):
        m = inp.panel_aud[prow, a]
        np.add.at(count, (s[pos[m]], d[pos[m]], h[pos[m]], a, seg[m]), 1)

    pooled = count.sum(2) / np.maximum(n_sess.sum(2), 1)[..., None, None]  # [s, d, a, g]
    return (count + shrink * pooled[:, :, None]) / (n_sess[..., None, None] + shrink)


def impacts_by_segment(cube: np.ndarray, vpv: np.ndarray, through_day: int) -> np.ndarray:
    """BVOD impacts [service, audience, segment] delivered up to `through_day`."""
    return np.einsum("sdh,sdhag->sag", cube[:, :through_day].sum(1), vpv)


# -------------------------------------------- step 3: segments and universes --
def segment_universes(inp: Inputs) -> np.ndarray:
    """People in each access segment, per audience: [segment, audience].

    Shares come from the Landscape survey; totals are Barb universes.
    """
    ls = inp.landscape
    seg = segment_index(*(ls[f"hh_uses_{c}"] for c in SERVICE_COL.values()))
    masks = audience_masks(ls)
    w = ls["weight"].to_numpy()
    out = np.zeros((N_SEG, len(AUDIENCES)))
    for a, name in enumerate(AUDIENCES):
        m = masks[name]
        share = np.bincount(seg[m], w[m], N_SEG) / w[m].sum()
        out[:, a] = share * inp.universes[name]
    return out


# --------------------------------------------- step 4: reach per BVOD service --
def nbd_reach(mean, k):
    """Share reached at least once when contacts are NBD with this mean and shape."""
    return 1 - (1 + np.asarray(mean) / k) ** (-k)


def solve_nbd_k(mean: float, reach: float) -> float:
    """The shape k at which an NBD with this mean reaches exactly this share."""
    if reach >= 1 - np.exp(-mean):  # more reach than even a Poisson allows
        return 1e6
    return float(brentq(lambda k: nbd_reach(mean, k) - reach, 1e-6, 1e6))


def census_account_curves(inp: Inputs, cube: np.ndarray) -> pd.DataFrame:
    """Daily cumulative impressions and accounts reached, per service (census)."""
    reached = (inp.account_freq.groupby(["service", "date"])["accounts_cumulative"].sum()
               .unstack("service").reindex(inp.dates))
    rows = []
    for i, svc in enumerate(SERVICES):
        cum = cube[i].sum((1, 2)).cumsum()
        u = inp.account_universe[svc]
        rows.append(pd.DataFrame({
            "service": svc, "day": np.arange(1, len(inp.dates) + 1), "impressions": cum,
            "accounts_reached": reached[svc].to_numpy(), "account_universe": u,
            "mean_per_account": cum / u, "account_reach": reached[svc].to_numpy() / u}))
    return pd.concat(rows, ignore_index=True)


def panel_viewing(inp: Inputs) -> tuple[list[np.ndarray], np.ndarray]:
    """Panel BVOD sessions per account and per person, by holder age group.

    Returns ([account, age group] per service, [person, service, age group]).
    """
    panel, ses, views = inp.panel, inp.sessions, inp.views
    prow = pd.Series(np.arange(len(panel)), index=panel["person_id"])
    h_of = ses.set_index("session_id")["holder_age_group"].cat.codes
    per_person = np.zeros((len(panel), len(SERVICES), len(AGE_GROUPS)))
    np.add.at(per_person, (prow[views["viewer_person_id"]].to_numpy(),
                           pd.Categorical(views["service"], SERVICES).codes,
                           h_of[views["session_id"]].to_numpy()), 1)
    per_account = []
    for svc in SERVICES:
        sv = ses[ses["service"] == svc]
        acct = pd.factorize(sv["account_holder_person_id"])[0]
        m = np.zeros((acct.max() + 1, len(AGE_GROUPS)))
        np.add.at(m, (acct, sv["holder_age_group"].cat.codes.to_numpy()), 1)
        per_account.append(m)
    return per_account, per_person


def campaign_ad_load(cube: np.ndarray, curves: pd.DataFrame, per_account) -> np.ndarray:
    """Share of sessions that carried the campaign: [service, holder age group].

    Census impressions per active account, divided by the panel's sessions per
    active account, split by the age-group profile of the census impressions.
    This is the campaign's delivery pattern, expressed so it can be replayed on
    panel viewing.
    """
    out = np.zeros((len(SERVICES), len(AGE_GROUPS)))
    for i, svc in enumerate(SERVICES):
        final = curves.loc[curves["service"] == svc, "mean_per_account"].iloc[-1]
        imp_share = cube[i].sum((0, 1)) / cube[i].sum()
        out[i] = final * len(per_account[i]) * imp_share / per_account[i].sum(0)
    return out


def _replay_k(sessions: np.ndarray, weight: np.ndarray, ad_load: np.ndarray) -> float:
    """NBD shape of exposure when the campaign is replayed on panel viewing.

    `sessions` is [unit, holder age group]. Each session carries the ad with
    the campaign's ad load for that group; k is solved from the resulting
    mean exposure and share of units reached.
    """
    w = weight / weight.sum()
    reach = 1 - w @ np.prod((1 - ad_load) ** sessions, axis=1)
    return solve_nbd_k(float((w * (sessions * ad_load).sum(1)).sum()), float(reach))


def person_shape_ratio(inp: Inputs, per_account, per_person, ad_load) -> pd.DataFrame:
    """How much more (or less) evenly exposure spreads over people than accounts.

    The census tells us how impressions pile up on *accounts*. The panel sees
    both sides of the conversion: sessions per account and sessions per person.
    So replay the campaign on the panel's BVOD viewing, solve an NBD shape for
    accounts and for each audience's people, and keep the ratio. Applied to the
    census shape, it turns an account curve into a people curve.
    """
    w = inp.panel["weight"].to_numpy()
    rows = []
    for i, svc in enumerate(SERVICES):
        k_acc = _replay_k(per_account[i], np.ones(len(per_account[i])), ad_load[i])
        has = inp.panel[f"hh_uses_{SERVICE_COL[svc]}"].to_numpy()
        for a, name in enumerate(AUDIENCES):
            m = has & inp.panel_aud[:, a]
            k_per = _replay_k(per_person[m, i], w[m], ad_load[i])
            rows.append((svc, name, k_acc, k_per, k_per / k_acc))
    return pd.DataFrame(rows, columns=["service", "audience", "k_account_panel",
                                       "k_person_panel", "ratio"])


# ------------------------------------------------------ step 5: de-duplicate --
def linear_by_segment(inp: Inputs, seg_universe: np.ndarray, through_day: int):
    """Linear reach from the panel: headline [audience] and by segment [segment, audience].

    The headline is the Barb number and is never altered. Segment-level rates
    are scaled so that, on the Landscape universes, they add back up to it.
    """
    w = inp.panel["weight"].to_numpy()
    seen = np.asarray(inp.lin[:, inp.spot_day <= through_day].sum(1)).ravel()
    reached = seen > 0
    seg = inp.panel["segment"].to_numpy()
    headline = np.zeros(len(AUDIENCES))
    impacts = np.zeros(len(AUDIENCES))
    rate = np.zeros((N_SEG, len(AUDIENCES)))
    for a, name in enumerate(AUDIENCES):
        m = inp.panel_aud[:, a]
        headline[a] = (w[m] * reached[m]).sum() / w[m].sum()
        impacts[a] = (w[m] * seen[m]).sum() / w[m].sum() * inp.universes[name]
        num = np.bincount(seg[m], w[m] * reached[m], N_SEG)
        den = np.bincount(seg[m], w[m], N_SEG)
        r = np.where(den > 0, num / np.maximum(den, 1e-9), headline[a])
        r *= headline[a] * inp.universes[name] / (r * seg_universe[:, a]).sum()
        rate[:, a] = np.clip(r, 0, 1)
    return headline, rate, impacts


def independent(lin: np.ndarray, vod: np.ndarray) -> np.ndarray:
    """Combined reach if every platform reached people independently."""
    return 1 - (1 - lin) * np.prod(1 - vod, axis=0)


def _pair_terms(rates: np.ndarray) -> np.ndarray:
    """One column per platform pair: how much a unit of correlation moves reach.

    `rates` is [platform, cell]. If platforms i and j are correlated by rho,
    the chance of being missed by both shifts by rho * sd_i * sd_j, and that
    only matters for people every other platform also missed.
    """
    sd = np.sqrt(rates * (1 - rates))
    cols = []
    for i, j in PAIRS:
        others = [k for k in range(len(rates)) if k not in (i, j)]
        cols.append(sd[i] * sd[j] * np.prod(1 - rates[others], axis=0))
    return np.column_stack(cols)


@dataclass
class DedupModel:
    rho: np.ndarray  # [audience, platform pair] exposure correlation within segments
    holdout_mae_independent: float
    holdout_mae_model: float
    n_campaigns: int

    def table(self) -> pd.DataFrame:
        cols = [f"{PLATFORMS[i]} x {PLATFORMS[j]}" for i, j in PAIRS]
        return pd.DataFrame(self.rho, index=AUDIENCES, columns=cols)

    def predict(self, lin: np.ndarray, vod: np.ndarray) -> np.ndarray:
        """lin [segment, audience], vod [service, segment, audience] -> reach rate."""
        est = independent(lin, vod)
        for a in range(len(AUDIENCES)):
            est[:, a] -= _pair_terms(np.vstack([lin[None, :, a], vod[:, :, a]])) @ self.rho[a]
        floor = np.maximum(lin, vod.max(0))  # can't reach fewer than the biggest platform
        return np.clip(est, floor, np.minimum(1, lin + vod.sum(0)))


def train_dedup_model(inp: Inputs, per_person: np.ndarray, ad_load: np.ndarray,
                      n_campaigns: int = 1500, seed: int = 7) -> DedupModel:
    """Learn how real overlap departs from independence, from the panel.

    The panel is single-source: for each member we know both the linear spots
    they saw and their BVOD sessions. So we stage many make-believe campaigns
    on it - random subsets of the linear schedule, and this campaign's BVOD
    delivery pattern dialled up or down at random - and for each one observe
    per-platform reach *and* the true combined reach inside every segment x
    audience cell. A regression then explains
        (true combined reach - independence estimate)
    with one correlation per pair of platforms, per audience. This is a small,
    readable stand-in for CFlight's machine-learning de-duplication models.
    """
    rng = np.random.default_rng(seed)
    panel = inp.panel
    w, seg = panel["weight"].to_numpy(), panel["segment"].to_numpy()
    cells = [(g, a) for g in range(N_SEG) for a in range(len(AUDIENCES))
             if ((seg == g) & inp.panel_aud[:, a]).sum() >= 40]
    in_cell = np.array([(seg == g) & inp.panel_aud[:, a] for g, a in cells])
    member = in_cell * w
    member /= member.sum(1, keepdims=True)
    cell_aud = np.array([a for _, a in cells])
    cell_n = in_cell.sum(1)
    channel = pd.Categorical(inp.spots["channel"]).codes

    zs, ys = [], []
    for _ in range(n_campaigns):
        if rng.random() < 0.2:
            lin = np.zeros(len(panel), bool)  # BVOD-only campaign
        else:
            p_ch = np.clip(rng.uniform(0.03, 1) * rng.uniform(0.3, 1.7, channel.max() + 1), 0, 1)
            lin = inp.lin @ (rng.random(channel.size) < p_ch[channel]) > 0
        dial = np.where(rng.random(len(SERVICES)) < 0.85,
                        np.exp(rng.uniform(np.log(0.05), np.log(4), len(SERVICES))), 0)
        q = np.minimum(ad_load * dial[:, None], 0.95)
        vod = rng.random(per_person.shape[:2]) < 1 - np.prod((1 - q) ** per_person, axis=2)
        reach = member @ np.column_stack([lin, vod, lin | vod.any(1)])
        rates = reach[:, :4].T
        zs.append(_pair_terms(rates))
        ys.append(reach[:, 4] - (1 - np.prod(1 - rates, axis=0)))
    z, y = np.vstack(zs), np.concatenate(ys)
    aud, n = np.tile(cell_aud, n_campaigns), np.tile(cell_n, n_campaigns)
    test = np.arange(len(y)) >= 0.8 * len(y)

    rho = np.zeros((len(AUDIENCES), len(PAIRS)))
    for a in range(len(AUDIENCES)):
        m = (aud == a) & ~test
        zw = z[m] * n[m, None]  # bigger cells are measured better
        rho[a] = -np.linalg.solve(zw.T @ z[m] + 1e-9 * np.eye(len(PAIRS)), zw.T @ y[m])
    fitted = -(z[test] * rho[aud[test]]).sum(1)
    wt = n[test] / n[test].sum()
    return DedupModel(rho, float((wt * np.abs(y[test])).sum()),
                      float((wt * np.abs(y[test] - fitted)).sum()), n_campaigns)


# ----------------------------------------------------------- step 6: frequency --
def nbd_frequency(reach: float, mean: float, max_freq: int = 10) -> np.ndarray:
    """P(exactly 0..max_freq-1 contacts) and P(max_freq or more), given reach and mean.

    One NBD is pinned to the two numbers already reported: its zero class is
    1 - reach and its mean is impacts / universe.
    """
    k = solve_nbd_k(mean, reach)
    pmf = nbinom.pmf(np.arange(max_freq), k, k / (k + mean))
    return np.append(pmf, 1 - pmf.sum())


# ------------------------------------------------------------------ pipeline --
@dataclass
class Result:
    through_day: int
    bvod_impacts: np.ndarray  # [service, audience]
    linear_impacts: np.ndarray  # [audience]
    seg_universe: np.ndarray  # [segment, audience]
    seg_impacts: np.ndarray  # [service, audience, segment]
    k_account: np.ndarray  # [service], solved from the census
    shape: pd.DataFrame  # panel replay: account vs people NBD shapes
    vod_rate_seg: np.ndarray  # share reached, [service, segment, audience]
    service_reach_seg: np.ndarray  # people, [service, segment, audience]
    linear_reach: np.ndarray  # rate, [audience]  (Barb headline)
    linear_rate_seg: np.ndarray  # rate, [segment, audience]
    ladder: pd.DataFrame  # combined reach under each de-duplication rule
    reach_total: np.ndarray  # people, [audience]
    reach_bvod: np.ndarray  # people, [audience]


@dataclass
class Calibration:
    """Everything prepared once per campaign and reused for every reporting day."""
    cube: np.ndarray  # cleaned impressions [service, day, device, holder age group]
    vpv: np.ndarray
    seg_universe: np.ndarray
    curves: pd.DataFrame  # census account build, by day
    per_account: list  # panel sessions [account, age group], per service
    per_person: np.ndarray  # panel sessions [person, service, age group]
    ad_load: np.ndarray  # [service, holder age group], full campaign
    dedup: DedupModel


def calibrate(inp: Inputs) -> Calibration:
    cube = clean_impressions(inp)
    curves = census_account_curves(inp, cube)
    per_account, per_person = panel_viewing(inp)
    ad_load = campaign_ad_load(cube, curves, per_account)
    return Calibration(cube, vpv_factors(inp), segment_universes(inp), curves, per_account,
                       per_person, ad_load, train_dedup_model(inp, per_person, ad_load))


def run(inp: Inputs, cal: Calibration, through_day: int | None = None) -> Result:
    through_day = through_day or len(inp.dates)
    U = cal.seg_universe
    seg_impacts = impacts_by_segment(cal.cube, cal.vpv, through_day)  # [s, a, g]

    # Step 4: people reached by each service, within each segment.
    today = cal.curves[cal.curves["day"] == through_day].set_index("service").loc[SERVICES]
    final = cal.curves.groupby("service")["impressions"].max()[SERVICES].to_numpy()
    k_account = np.array([solve_nbd_k(m, r) for m, r in
                          zip(today["mean_per_account"], today["account_reach"])])
    delivered = today["impressions"].to_numpy() / final  # share of the campaign run so far
    shape = person_shape_ratio(inp, cal.per_account, cal.per_person,
                               cal.ad_load * delivered[:, None])
    ratio = shape["ratio"].to_numpy().reshape(len(SERVICES), len(AUDIENCES))
    k_person = k_account[:, None] * ratio  # [s, a]
    mean = seg_impacts.transpose(0, 2, 1) / np.maximum(U, 1e-9)[None]  # [s, g, a]
    vod_rate = nbd_reach(mean, k_person[:, None, :]) * SEG_HAS.T[:, :, None]

    # Step 5: combine with linear inside each segment, then add segments up.
    lin_head, lin_rate, lin_impacts = linear_by_segment(inp, U, through_day)
    univ = inp.universes[AUDIENCES].to_numpy()
    svc_people = (vod_rate * U[None]).sum(1)  # [s, a]
    ladder = pd.DataFrame({
        "Add platforms up (no de-duplication)": lin_head * univ + svc_people.sum(0),
        "Independence across the whole audience": independent(lin_head, svc_people / univ) * univ,
        "Independence within access segments": (independent(lin_rate, vod_rate) * U).sum(0),
        "Panel-trained overlap model within segments":
            (cal.dedup.predict(lin_rate, vod_rate) * U).sum(0),
    }, index=AUDIENCES)
    reach_bvod = (cal.dedup.predict(np.zeros_like(lin_rate), vod_rate) * U).sum(0)
    return Result(through_day, seg_impacts.sum(2), lin_impacts, U, seg_impacts, k_account, shape,
                  vod_rate, vod_rate * U[None], lin_head, lin_rate, ladder,
                  ladder.iloc[:, -1].to_numpy(), reach_bvod)
