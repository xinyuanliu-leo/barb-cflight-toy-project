"""All knobs for the synthetic world live here.

Nothing in this file is a real Barb / broadcaster figure. Values are chosen so
the toy *looks* like the UK (roughly the right universes, age skews, service
sizes and campaign weights) while staying small enough to run in seconds.
"""
from __future__ import annotations

import numpy as np

SEED = 20261005

# The toy world is a scale model of the UK: one synthetic person stands for
# SCALE real people. Multiply any toy count by SCALE for a "UK-equivalent".
SCALE = 250
N_HOUSEHOLDS = 123_000

# ---------------------------------------------------------------- campaign --
CAMPAIGN_NAME = "Toy Brand - Autumn 2026"
CAMPAIGN_START = "2026-10-05"  # a Monday
N_DAYS = 28
CLOCK_NUMBERS = ["TOY/AUTM001/030", "TOY/AUTM002/020"]
CLOCK_SHARE = [0.7, 0.3]

LINEAR_ADULT_TVRS = 300.0  # campaign weight bought on linear
# BVOD impressions bought per service, in toy units (x SCALE = UK-equivalent).
BVOD_IMPRESSION_TARGET = {"ITVX": 40_000, "Channel 4": 28_000, "Sky VOD": 18_000}
# First-party targeting skew by registered age of the account holder.
BVOD_TARGETING_SKEW = {"16-34": 1.4, "35-54": 1.0, "55+": 0.7}
BVOD_WEEKLY_CAP = 5  # max impressions per account per week
P_UNKNOWN_DEVICE = 0.02  # impressions logged without a device classification
P_UNKNOWN_HOLDER_AGE = 0.06  # impressions on accounts with no usable age

# ------------------------------------------------------------- demography --
AGE_BANDS = ["4-15", "16-24", "25-34", "35-44", "45-54", "55-64", "65+"]
AGE_EDGES = np.array([16, 25, 35, 45, 55, 65])  # np.digitize boundaries

REGIONS = {
    "London": 0.19, "Midlands": 0.15, "North West": 0.11, "Yorkshire": 0.09,
    "South & South East": 0.09, "East of England": 0.07, "Scotland": 0.08,
    "Wales": 0.05, "North East": 0.045, "West": 0.04, "South West": 0.035,
    "Northern Ireland": 0.03, "Border": 0.02,
}

# Head of household age band (index into AGE_BANDS[1:]).
HEAD_AGE_P = [0.05, 0.17, 0.18, 0.17, 0.16, 0.27]
P_ONE_ADULT = [0.40, 0.33, 0.25, 0.25, 0.30, 0.48]
P_THREE_ADULTS = [0.30, 0.06, 0.05, 0.22, 0.20, 0.03]
P_CHILDREN = [0.08, 0.30, 0.50, 0.28, 0.04, 0.005]
N_CHILDREN_P = [0.45, 0.40, 0.15]
P_ABC1 = 0.55

# ------------------------------------------------------- platform access ----
P_CTV = [0.92, 0.90, 0.88, 0.82, 0.74, 0.58]  # connected TV, by head age
P_NO_LINEAR = [0.22, 0.18, 0.10, 0.06, 0.03, 0.01]  # broadband-only homes
P_SKY_BASE, P_SKY_KIDS, P_SKY_ABC1 = 0.24, 0.08, 0.05
P_OTHER_PAY = 0.14

# ----------------------------------------------------- viewing propensity ---
# Relative commercial linear viewing by AGE_BANDS; heavy old skew, as in life.
LINEAR_AGE = [0.35, 0.22, 0.40, 0.70, 1.00, 1.40, 1.90]
LINEAR_GAMMA_SHAPE = 1.5
VOD_AGE = [0.0, 1.5, 1.5, 1.25, 0.95, 0.65, 0.40]
VOD_GAMMA_SHAPE = 0.45
TVLOVE_SIGMA = 0.35  # shared taste for TV: correlates linear and VOD
NO_LINEAR_VOD_BOOST = 1.35
SERVICE_TASTE_SIGMA = 0.9  # person x BVOD service taste, lognormal

# BVOD services. reg = registration rate by adult age band (16-24 ... 65+),
# sessions = mean sessions per registered account over the campaign.
SERVICES = {
    "ITVX": dict(sales_house="ITV", reg=[0.42, 0.50, 0.50, 0.46, 0.38, 0.26], sessions=8.0),
    "Channel 4": dict(sales_house="4 Sales", reg=[0.40, 0.38, 0.29, 0.22, 0.15, 0.08], sessions=6.0),
    "Sky VOD": dict(sales_house="Sky Media", reg=None, sessions=9.0),  # one account per Sky home
}
DEVICES = ["tv", "mobile_tablet", "desktop"]
P_TV_DEVICE = [0.50, 0.62, 0.72, 0.76, 0.82, 0.86]  # by holder age, CTV homes
P_TV_DEVICE_SKY = 0.92
P_MOBILE_GIVEN_NOT_TV = 0.7
# Who is in the room for a TV-set session on someone's account.
P_HOLDER_PRESENT, P_OTHER_ADULT_PRESENT, P_CHILD_PRESENT = 0.85, 0.40, 0.25

# ------------------------------------------------------------ linear TV -----
DAYPARTS = {  # name: (start hour, end hour, rating multiplier, share of spots)
    "Breakfast": (6.0, 9.5, 0.5, 0.10),
    "Daytime": (9.5, 17.5, 0.5, 0.30),
    "Early Peak": (17.5, 20.0, 1.2, 0.20),
    "Late Peak": (20.0, 23.0, 2.0, 0.30),
    "Post Peak": (23.0, 24.5, 0.5, 0.10),
}
# channel: sales house, spots, size, pay-TV only, age skew (AGE_BANDS order),
# male / female multiplier, ABC1 / C2DE multiplier
CHANNELS = {
    "ITV1": ("ITV", 70, 3.0, False, [.6, .6, .7, .9, 1.0, 1.2, 1.4], (1.0, 1.0), (1.0, 1.0)),
    "ITV2": ("ITV", 40, 0.45, False, [.8, 1.8, 1.6, 1.1, .8, .6, .4], (0.8, 1.2), (0.9, 1.1)),
    "ITV3": ("ITV", 40, 0.6, False, [.2, .2, .3, .5, .9, 1.5, 2.2], (0.8, 1.2), (0.9, 1.1)),
    "ITV4": ("ITV", 25, 0.35, False, [.3, .5, .8, 1.0, 1.2, 1.3, 1.2], (1.8, 0.5), (0.9, 1.1)),
    "Channel 4": ("4 Sales", 60, 1.3, False, [.5, .9, 1.1, 1.1, 1.1, 1.0, .9], (1.0, 1.0), (1.2, 0.8)),
    "E4": ("4 Sales", 40, 0.4, False, [.9, 2.2, 1.8, 1.0, .6, .4, .2], (0.9, 1.1), (1.0, 1.0)),
    "More4": ("4 Sales", 25, 0.3, False, [.2, .3, .5, .8, 1.1, 1.4, 1.6], (0.9, 1.1), (1.3, 0.7)),
    "Film4": ("4 Sales", 25, 0.35, False, [.4, .6, .8, 1.0, 1.1, 1.2, 1.2], (1.2, 0.8), (1.0, 1.0)),
    "U&Dave": ("4 Sales", 25, 0.35, False, [.4, .9, 1.4, 1.4, 1.1, .8, .5], (1.5, 0.6), (1.0, 1.0)),
    "Channel 5": ("Sky Media", 50, 0.9, False, [.8, .4, .6, .8, 1.0, 1.3, 1.6], (0.9, 1.1), (0.8, 1.25)),
    "Sky Showcase": ("Sky Media", 25, 0.5, True, [.8, 1.1, 1.2, 1.1, 1.0, .9, .7], (1.0, 1.0), (1.0, 1.0)),
    "Sky Atlantic": ("Sky Media", 25, 0.5, True, [.2, .9, 1.3, 1.3, 1.1, .9, .6], (1.1, 0.9), (1.3, 0.7)),
    "Sky Sports Main Event": ("Sky Media", 25, 1.2, True, [.6, 1.1, 1.2, 1.2, 1.1, 1.0, .8], (2.0, 0.4), (1.0, 1.0)),
    "Sky News": ("Sky Media", 25, 0.3, True, [.1, .4, .7, .9, 1.1, 1.3, 1.5], (1.1, 0.9), (1.2, 0.8)),
}
CHANNEL_LOYALTY_SIGMA = 0.8  # person x channel taste, lognormal

# -------------------------------------------------------------- samples -----
PANEL_HOUSEHOLDS = 5_300  # Barb's real panel is ~5,300 homes (later ~7,000)
LANDSCAPE_RESPONDENTS = 8_000

# --------------------------------------------------------------- audiences --
AUDIENCES = ["Adults 16+", "Adults 16-34", "ABC1 Adults", "Housepersons with Children"]
