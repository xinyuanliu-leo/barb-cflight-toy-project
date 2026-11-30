"""Build the synthetic world and write every data file.  `python -m cflight_toy.generate`"""
from __future__ import annotations

from pathlib import Path

from . import observe, world

DATA = Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    w = world.simulate()
    observe.write_inputs(w, observe.write_truth(w, DATA), DATA)
    for f in sorted(DATA.rglob("*.csv*")):
        print(f"{f.stat().st_size / 1024:9.0f} KB  {f.relative_to(DATA.parent)}")


if __name__ == "__main__":
    main()
