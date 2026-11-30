"""Ground truth: a synthetic UK TV population and everything it watched.

This module plays the part of reality. It knows which *person* saw which ad,
on which service - the thing no real measurement system can observe directly.
`observe.py` then throws most of that away and keeps only what Barb, the
broadcasters and a survey would actually see.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as C

ADULT_LO = np.array([16, 25, 35, 45, 55, 65])
ADULT_HI = np.array([24, 34, 44, 54, 64, 90])
N_SLOTS = 6  # per household: up to 3 adults then up to 3 children


@dataclass
class World:
    households: pd.DataFrame
    persons: pd.DataFrame
    members: np.ndarray  # [household, slot] -> person index, -1 if empty
    spots: pd.DataFrame
    lin_person: np.ndarray  # linear exposures as (person, spot) pairs
    lin_spot: np.ndarray
    accounts: pd.DataFrame
    sessions: pd.DataFrame  # every BVOD viewing session in the campaign window
    view_session: np.ndarray  # who was watching: (session, person) pairs
    view_person: np.ndarray


def age_band(age: np.ndarray) -> np.ndarray:
    """Index into config.AGE_BANDS."""
    return np.digitize(age, C.AGE_EDGES)


def holder_age_group(band: np.ndarray) -> np.ndarray:
    """Collapse AGE_BANDS index to the 3 first-party age groups (0, 1, 2)."""
    return np.clip((band - 1) // 2, 0, 2)


HOLDER_AGE_GROUPS = list(C.BVOD_TARGETING_SKEW)


# ------------------------------------------------------------- population ---
def _build_population(rng: np.random.Generator):
    n = C.N_HOUSEHOLDS
    hb = rng.choice(6, n, p=C.HEAD_AGE_P)
    head_age = rng.integers(ADULT_LO[hb], ADULT_HI[hb] + 1)
    p1 = np.array(C.P_ONE_ADULT)[hb]
    p3 = np.array(C.P_THREE_ADULTS)[hb]
    u = rng.random(n)
    n_adults = np.where(u < p1, 1, np.where(u < p1 + (1 - p1) * p3, 3, 2))
    has_kids = rng.random(n) < np.array(C.P_CHILDREN)[hb]
    n_kids = has_kids * rng.choice([1, 2, 3], n, p=C.N_CHILDREN_P)

    head_sex = rng.integers(0, 2, n)  # 1 = female
    parts = [(np.arange(n), head_age, head_sex, np.zeros(n, int))]

    m2 = np.flatnonzero(n_adults >= 2)
    age2 = np.clip(head_age[m2] + np.rint(rng.normal(0, 3, m2.size)), 16, 95).astype(int)
    sex2 = np.where(rng.random(m2.size) < 0.9, 1 - head_sex[m2], head_sex[m2])
    parts.append((m2, age2, sex2, np.ones(m2.size, int)))

    m3 = np.flatnonzero(n_adults == 3)
    h3 = head_age[m3]
    age3 = np.where(
        (h3 >= 40) & (h3 < 70), rng.integers(16, 30, m3.size),  # adult children
        np.where(h3 >= 70, rng.integers(40, 61, m3.size),
                 np.clip(h3 + np.rint(rng.normal(0, 4, m3.size)), 16, 95)),  # sharers
    ).astype(int)
    parts.append((m3, age3, rng.integers(0, 2, m3.size), np.full(m3.size, 2)))

    for k in range(3):
        mk = np.flatnonzero(n_kids > k)
        parts.append((mk, rng.integers(4, 16, mk.size), rng.integers(0, 2, mk.size),
                      np.full(mk.size, 3 + k)))

    hh = np.concatenate([p[0] for p in parts])
    order = np.lexsort((np.concatenate([p[3] for p in parts]), hh))
    hh = hh[order]
    age = np.concatenate([p[1] for p in parts])[order]
    female = np.concatenate([p[2] for p in parts])[order]
    slot = np.concatenate([p[3] for p in parts])[order]

    members = np.full((n, N_SLOTS), -1)
    members[hh, slot] = np.arange(hh.size)

    # One houseperson (main shopper) per home; more often the woman in a couple.
    s0 = head_sex
    s1 = np.where(members[:, 1] >= 0, female[np.maximum(members[:, 1], 0)], s0)
    female_slot = np.where(s0 == 1, 0, 1)
    coin = rng.random(n)
    hp_slot = np.where(s0 != s1, np.where(coin < 0.75, female_slot, 1 - female_slot),
                       (coin < 0.5).astype(int))
    hp_slot = np.where(n_adults >= 2, hp_slot, 0)

    no_linear = rng.random(n) < np.array(C.P_NO_LINEAR)[hb]
    abc1 = rng.random(n) < C.P_ABC1
    sky = rng.random(n) < C.P_SKY_BASE + C.P_SKY_KIDS * has_kids + C.P_SKY_ABC1 * abc1
    no_linear &= ~sky
    households = pd.DataFrame({
        "hh_id": np.arange(n),
        "region": rng.choice(list(C.REGIONS), n, p=np.array(list(C.REGIONS.values()))
                             / sum(C.REGIONS.values())),
        "hh_size": n_adults + n_kids,
        "n_adults": n_adults,
        "n_children": n_kids,
        "social_grade": np.where(abc1, "ABC1", "C2DE"),
        "connected_tv": rng.random(n) < np.array(C.P_CTV)[hb],
        "pay_tv": sky | ((rng.random(n) < C.P_OTHER_PAY) & ~no_linear),
        "sky_home": sky,
        "no_linear": no_linear,
    })

    band = age_band(age)
    npers = hh.size
    tvlove = np.exp(rng.normal(-C.TVLOVE_SIGMA**2 / 2, C.TVLOVE_SIGMA, npers))
    lin = (np.array(C.LINEAR_AGE)[band] * tvlove * ~no_linear[hh]
           * rng.gamma(C.LINEAR_GAMMA_SHAPE, 1 / C.LINEAR_GAMMA_SHAPE, npers))
    vod = (np.array(C.VOD_AGE)[band] * np.sqrt(tvlove)
           * np.where(no_linear[hh], C.NO_LINEAR_VOD_BOOST, 1.0)
           * rng.gamma(C.VOD_GAMMA_SHAPE, 1 / C.VOD_GAMMA_SHAPE, npers))
    persons = pd.DataFrame({
        "person_id": np.arange(npers),
        "hh_id": hh,
        "slot": slot,
        "age": age,
        "age_band": np.array(C.AGE_BANDS)[band],
        "band": band,
        "sex": np.where(female == 1, "F", "M"),
        "social_grade": households["social_grade"].to_numpy()[hh],
        "region": households["region"].to_numpy()[hh],
        "is_houseperson": (slot == hp_slot[hh]),
        "hh_has_children": has_kids[hh],
        "linear_propensity": lin,
        "vod_propensity": vod,
    })
    return households, persons, members


# ------------------------------------------------------------------- BVOD ---
def _build_accounts(rng, households, persons, members):
    band = persons["band"].to_numpy()
    hh = persons["hh_id"].to_numpy()
    vod = persons["vod_propensity"].to_numpy()
    ctv = households["connected_tv"].to_numpy()
    adults = np.flatnonzero(band >= 1)
    frames = []
    for service, spec in C.SERVICES.items():
        if spec["reg"] is None:  # Sky: one account per Sky home, held by the head
            hh_ids = np.flatnonzero(households["sky_home"].to_numpy())
            holder = members[hh_ids, 0]
            adult_slots = members[hh_ids, :3]
            hh_vod = np.where(adult_slots >= 0, vod[np.maximum(adult_slots, 0)], 0).sum(1)
            raw = hh_vod**0.7
        else:
            het = vod[adults] / np.array(C.VOD_AGE)[band[adults]]
            p = (np.array(spec["reg"])[band[adults] - 1] * np.where(ctv[hh[adults]], 1.1, 0.6)
                 * np.minimum(het, 2.5) ** 0.4)
            holder = adults[rng.random(adults.size) < np.clip(p, 0, 0.95)]
            raw = vod[holder] * np.where(ctv[hh[holder]], 1.3, 0.7)
        sig = C.SERVICE_TASTE_SIGMA  # taste for this particular service
        raw = raw * np.exp(rng.normal(-sig**2 / 2, sig, holder.size))
        mu = spec["sessions"] * raw / raw.mean()
        frames.append(pd.DataFrame({
            "service": service, "holder": holder, "hh_id": hh[holder],
            "n_sessions": rng.poisson(mu),
        }))
    accounts = pd.concat(frames, ignore_index=True)
    accounts["holder_age_group"] = holder_age_group(band[accounts["holder"].to_numpy()])
    return accounts


def _build_sessions(rng, households, persons, members, accounts):
    band = persons["band"].to_numpy()
    ctv = households["connected_tv"].to_numpy()
    acct = np.repeat(np.arange(len(accounts)), accounts["n_sessions"].to_numpy())
    n = acct.size
    service = accounts["service"].to_numpy()[acct]
    holder = accounts["holder"].to_numpy()[acct]
    hh = accounts["hh_id"].to_numpy()[acct]
    is_sky = service == "Sky VOD"

    day_w = np.where(np.arange(C.N_DAYS) % 7 >= 5, 1.25, 1.0)
    day = rng.choice(C.N_DAYS, n, p=day_w / day_w.sum())

    p_tv = np.where(is_sky, C.P_TV_DEVICE_SKY,
                    np.array(C.P_TV_DEVICE)[band[holder] - 1] * ctv[hh])
    on_tv = rng.random(n) < p_tv
    device = np.where(on_tv, 0, np.where(rng.random(n) < C.P_MOBILE_GIVEN_NOT_TV, 1, 2))

    # Who is watching. Personal devices: the account holder. TV set: the room.
    tv = np.flatnonzero(on_tv)
    room = members[hh[tv]]  # [tv sessions, slot]
    is_holder = room == holder[tv][:, None]
    p = np.where(np.arange(N_SLOTS)[None, :] < 3, C.P_OTHER_ADULT_PRESENT, C.P_CHILD_PRESENT)
    p = np.where(is_sky[tv][:, None], p + 0.10, p)  # the Sky box is the family set
    p = np.where(is_holder, np.where(is_sky[tv][:, None], 0.65, C.P_HOLDER_PRESENT), p)
    present = (rng.random(room.shape) < p) & (room >= 0)
    present |= is_holder & ~present.any(1)[:, None]  # someone has to be there
    r, s = np.nonzero(present)
    view_session = np.concatenate([tv[r], np.flatnonzero(~on_tv)])
    view_person = np.concatenate([room[r, s], holder[~on_tv]])
    order = np.argsort(view_session, kind="stable")

    # Which sessions carried the campaign's ad (first-party targeted, capped).
    skew = np.array(list(C.BVOD_TARGETING_SKEW.values()))[
        accounts["holder_age_group"].to_numpy()[acct]]
    u, tie = rng.random(n), rng.random(n)
    week = day // 7
    impression = np.zeros(n, bool)
    for svc, target in C.BVOD_IMPRESSION_TARGET.items():
        idx = np.flatnonzero(service == svc)
        q = target / skew[idx].sum()
        for _ in range(4):  # nudge q so the capped total lands on the booking
            chosen = idx[u[idx] < q * skew[idx]]
            rank = (pd.DataFrame({"a": acct[chosen], "w": week[chosen], "t": tie[chosen]})
                    .groupby(["a", "w"])["t"].rank(method="first").to_numpy())
            kept = chosen[rank <= C.BVOD_WEEKLY_CAP]
            q *= target / kept.size
        impression[kept] = True

    sessions = pd.DataFrame({
        "session_id": np.arange(n),
        "account": acct,
        "service": service,
        "holder": holder,
        "hh_id": hh,
        "day": day,
        "device": np.array(C.DEVICES)[device],
        "holder_age_group": np.array(HOLDER_AGE_GROUPS)[
            accounts["holder_age_group"].to_numpy()[acct]],
        "impression": impression,
        "clock_number": rng.choice(C.CLOCK_NUMBERS, n, p=C.CLOCK_SHARE),
        "device_unknown": rng.random(n) < C.P_UNKNOWN_DEVICE,
        "age_unknown": rng.random(n) < C.P_UNKNOWN_HOLDER_AGE,
    })
    return sessions, view_session[order], view_person[order]


# ----------------------------------------------------------------- linear ---
def _build_linear(rng, households, persons):
    rows = []
    dp_names = list(C.DAYPARTS)
    dp_share = np.array([v[3] for v in C.DAYPARTS.values()])
    for ch_i, (ch, (house, n_spots, size, *_)) in enumerate(C.CHANNELS.items()):
        dp = rng.choice(len(dp_names), n_spots, p=dp_share)
        lo = np.array([C.DAYPARTS[d][0] for d in dp_names])[dp]
        hi = np.array([C.DAYPARTS[d][1] for d in dp_names])[dp]
        mult = np.array([C.DAYPARTS[d][2] for d in dp_names])[dp]
        rows.append(pd.DataFrame({
            "channel": ch, "ch_i": ch_i, "sales_house": house,
            "day": rng.integers(0, C.N_DAYS, n_spots),
            "dp_i": dp, "daypart": np.array(dp_names)[dp],
            "hour": lo + rng.random(n_spots) * (hi - lo),
            "size": size * mult * np.exp(rng.normal(0, 0.35, n_spots)),
            "clock_number": rng.choice(C.CLOCK_NUMBERS, n_spots, p=C.CLOCK_SHARE),
        }))
    spots = pd.concat(rows).sort_values(["day", "hour"]).reset_index(drop=True)
    spots.insert(0, "spot_id", [f"LIN{i + 1:04d}" for i in range(len(spots))])

    band = persons["band"].to_numpy()
    female = (persons["sex"] == "F").to_numpy()
    abc1 = (persons["social_grade"] == "ABC1").to_numpy()
    pay = households["pay_tv"].to_numpy()[persons["hh_id"].to_numpy()]
    npers = len(persons)
    aff = np.empty((npers, len(C.CHANNELS)), np.float32)
    for i, (_, _, _, pay_only, age_skew, sex_m, grade_m) in enumerate(C.CHANNELS.values()):
        loyalty = np.exp(rng.normal(-C.CHANNEL_LOYALTY_SIGMA**2 / 2,
                                    C.CHANNEL_LOYALTY_SIGMA, npers))
        aff[:, i] = (np.array(age_skew)[band] * np.where(female, sex_m[1], sex_m[0])
                     * np.where(abc1, grade_m[0], grade_m[1]) * loyalty
                     * (pay if pay_only else 1.0))
    aff *= persons["linear_propensity"].to_numpy()[:, None].astype(np.float32)

    dpf = np.ones((npers, len(dp_names)), np.float32)
    daytime = dp_names.index("Daytime")
    home_by_day = (band == 6) | (persons["is_houseperson"] & persons["hh_has_children"]).to_numpy()
    dpf[:, daytime] = np.where(band == 6, 1.5, np.where(home_by_day, 1.2, 0.75))

    ch_i, dp_i, size = (spots[c].to_numpy() for c in ("ch_i", "dp_i", "size"))

    # Scale so the schedule delivers the booked adult TVRs.
    sample = rng.choice(np.flatnonzero(band >= 1), 30_000, replace=False)
    x = aff[sample][:, ch_i] * dpf[sample][:, dp_i] * size[None, :]
    lo, hi = 0.0, 5.0
    for _ in range(40):
        kappa = (lo + hi) / 2
        tvrs = 100 * (1 - np.exp(-kappa * x)).mean(0).sum()
        lo, hi = (kappa, hi) if tvrs < C.LINEAR_ADULT_TVRS else (lo, kappa)

    lp, ls = [], []
    for s in range(len(spots)):
        p = 1 - np.exp(-kappa * size[s] * aff[:, ch_i[s]] * dpf[:, dp_i[s]])
        seen = np.flatnonzero(rng.random(npers) < p)
        lp.append(seen)
        ls.append(np.full(seen.size, s))
    return spots, np.concatenate(lp), np.concatenate(ls)


def simulate(seed: int = C.SEED) -> World:
    rng = np.random.default_rng(seed)
    households, persons, members = _build_population(rng)
    accounts = _build_accounts(rng, households, persons, members)
    sessions, view_session, view_person = _build_sessions(
        rng, households, persons, members, accounts)
    spots, lin_person, lin_spot = _build_linear(rng, households, persons)
    return World(households, persons, members, spots, lin_person, lin_spot,
                 accounts, sessions, view_session, view_person)
