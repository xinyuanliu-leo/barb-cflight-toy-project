# Barb CFlight toy project

A small, fully synthetic UK TV world for walking through how CFlight-style
measurement gets from **linear TV panel data + BVOD ad-server data** to
**de-duplicated reach and frequency**.

The point of making the data up is that the synthetic world has an answer key.
We know which person really saw which ad on which service, so every step of the
method can be checked against the truth it is trying to estimate.

**Start with [WALKTHROUGH.md](WALKTHROUGH.md).** It runs one campaign through the
six steps, with the estimate next to the truth at each one.

[CFlight_Deduplication_Methodology.pptx](CFlight_Deduplication_Methodology.pptx) is the
same material as a 16-slide deck, with speaker notes.

> Nothing here is real Barb, broadcaster or advertiser data, and this is not
> CFlight's actual model. See [What is real and what is toy](#what-is-real-and-what-is-toy).

## Run it

```bash
pip install -r requirements.txt
```

```bash
python -m cflight_toy.generate      # build the world, write data/  (about 10 s)
```

```bash
python -m cflight_toy.walkthrough   # run the method, write WALKTHROUGH.md
```

```bash
python -m cflight_toy.robustness    # optional: re-run with 20 other panels (about 90 s)
```

```bash
python -m pytest -q
```

Everything is seeded. Regenerating gives byte-identical files.

## What is in here

```
cflight_toy/
  config.py        every knob of the synthetic world and the campaign
  world.py         ground truth: households, people, accounts, viewing, ad exposure
  observe.py       what measurement can see: panel, survey, broadcaster feeds
  methodology.py   the six steps; reads data/inputs/ only
  truth.py         the answer key; reads data/truth/
  walkthrough.py   runs the steps and writes WALKTHROUGH.md
  robustness.py    repeats the run with different panel draws
data/
  inputs/barb/           universes, panel members, linear spot viewing, BVOD viewing
  inputs/broadcasters/   linear as-run log, BVOD impressions, account frequency, account universes
  inputs/landscape/      survey of which BVOD services each home uses
  truth/                 one row per person: what they were really exposed to
  robustness.csv         errors from the 20 re-runs
```

`methodology.py` never opens `data/truth/`, and no input file links a BVOD
account to a person outside the panel. That separation is the whole exercise.

## The synthetic world

A 1:250 scale model of the UK: 123,000 households and about 255,000 people aged
4+, of whom 214,000 are adults standing for roughly 53 million. Multiply any count in `data/` by 250
for a UK-equivalent.

* **People** have an age, sex, social grade, region and household. Linear
  viewing rises steeply with age; BVOD viewing falls with it. Some young homes
  watch no linear TV at all.
* **BVOD accounts** are the awkward part, on purpose. ITVX and Channel 4
  accounts belong to an individual but are watched on shared TV sets. Sky VOD
  has one account per household. Viewing is concentrated in a minority of heavy
  accounts.
* **The campaign** is 28 days from 5 October 2026: 500 linear spots across ITV,
  4 Sales and Sky Media channels (about 300 adult TVRs), plus 21.5 million
  UK-equivalent BVOD impressions across ITVX, Channel 4 and Sky VOD, skewed
  towards younger account holders and frequency-capped.
* **Measurement** sees a 5,300-home people panel, an 8,000-adult survey of
  service access, and aggregated daily feeds from each broadcaster's ad server.

## The method, in one paragraph

1. **Clean** the impression feeds (fill missing device and age classifications).
2. **Impressions to impacts** with viewers-per-view factors from the panel.
3. **Segment** the audience by which BVOD services the home uses, and size the
   segments from the survey.
4. **Reach per service**: a negative binomial distribution (NBD) describes how
   impressions concentrate on accounts; the panel translates accounts to people.
5. **De-duplicate** linear and each BVOD service within each segment, using
   overlap patterns learned from the single-source panel.
6. **Frequency** from an NBD pinned to total reach and total impacts.

## What is real and what is toy

**From published descriptions of CFlight:** the inputs (Barb panel linear
impacts and reach, census BVOD impressions and account reach, a Landscape
survey), the six-step outline, VPV factors built from Barb data, universes
segmented by platform access, an NBD per BVOD service, machine-learning models
for de-duplication across services, and daily de-duplicated reach as an output.

**This project's own stand-ins:** everything inside those steps. RSMB's models
are not public. In particular the account-to-people shape ratio in step 4 and
the pairwise-correlation regression in step 5 are simple, readable choices made
here, not reconstructions. The world is also kinder than reality: no survey
misreporting, classifications missing at random, three BVOD services, four of
the fourteen traded audiences.

**Not Barb figures:** universes, service sizes, ratings and campaign weights are
tuned to look plausible for the UK, nothing more.

## Sources

* Thinkbox, [Measurement: CFlight](https://www.thinkbox.tv/how-to-use-tv/advanced-tv/measurement-cflight)
* Barb, [CFlight](https://www.barb.co.uk/viewing-data/cflight/)
* Barb, [CFlight reporting extends to traded audiences](https://www.barb.co.uk/news/cflight-reporting-extends-to-traded-audiences/)
* Barb, [Barb to assume governance responsibility for CFlight from January 2024](https://www.barb.co.uk/news/barb-to-assume-governance-responsibility-for-cflight-from-january-2024/)
