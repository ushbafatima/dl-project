"""download the public sparc tables into data/raw/sparc.

    python scripts/download_sparc.py
"""

from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

BASE_URL = "https://astroweb.case.edu/SPARC/"
FILES = ("SPARC_Lelli2016c.mrt", "Rotmod_LTG.zip")
OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "sparc"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = OUT / name
        if not target.exists():
            print(f"downloading {name}")
            urllib.request.urlretrieve(BASE_URL + name, target)
    with zipfile.ZipFile(OUT / "Rotmod_LTG.zip") as z:
        z.extractall(OUT / "rotmod")
    print(f"{len(list((OUT / 'rotmod').glob('*.dat')))} rotation curves in {OUT}")


if __name__ == "__main__":
    main()
