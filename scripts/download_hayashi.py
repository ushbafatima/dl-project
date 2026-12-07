"""per-galaxy best-fit table of hayashi et al. (pasj, arxiv 2507.22155, table a.1) as a csv.

    python scripts/download_hayashi.py

reads the latex source of the arxiv version (the paper publishes medians, no posteriors) and writes
data/raw/hayashi2025/table_a1.csv: one row per galaxy, each parameter as median, err_lo, err_hi.
the slope at 0.5 kpc used in protocol 8 is computed from these by slope_at.
"""

from __future__ import annotations

import io
import re
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://arxiv.org/e-print/2507.22155v2"
TABLE_FILE = "tab_01_ver02.tex"
OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "hayashi2025"
COLUMNS = ("log10_rho0", "log10_b_halo", "q", "alpha", "beta", "gamma", "ml_disk", "ml_bulge", "distance", "inclination")
VALUE = re.compile(r"\$\s*([-\d.]+)\^\{\+([\d.]+)\}_\{-([\d.]+)\}\s*\$")


def parse_row(line: str) -> dict | None:
    cells = [c.strip() for c in line.split("\\\\")[0].split("&")]
    if len(cells) != len(COLUMNS) + 2 or not VALUE.search(cells[1]):
        return None  # header, caption or layout line: data rows start with a value and its errors
    row = {"name": cells[0], "chi2_red": float(cells[-1])}
    for col, cell in zip(COLUMNS, cells[1:-1]):
        m = VALUE.search(cell)
        med, hi, lo = (float(m.group(1)), float(m.group(2)), float(m.group(3))) if m else (np.nan,) * 3  # \cdots: no bulge
        row |= {col: med, f"{col}_err_lo": lo, f"{col}_err_hi": hi}
    return row


def slope_at(r_kpc: float, table: pd.DataFrame) -> np.ndarray:
    """log density slope of their median profile at r in the disk plane (flattened radius = r there)."""
    x = r_kpc / 10 ** table["log10_b_halo"]
    a, b, g = table["alpha"], table["beta"], table["gamma"]
    return np.asarray(g + (b - g) * x**a / (1 + x**a))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(urllib.request.Request(URL, headers={"User-Agent": "research-client"})) as r:
        archive = tarfile.open(fileobj=io.BytesIO(r.read()), mode="r:gz")
    text = archive.extractfile(TABLE_FILE).read().decode("utf-8")  # read in memory, nothing is extracted to disk
    table = pd.DataFrame([row for line in text.splitlines() if (row := parse_row(line))])
    table["slope_0p5kpc"] = slope_at(0.5, table)
    table.to_csv(OUT / "table_a1.csv", index=False)
    print(f"{len(table)} galaxies in {OUT / 'table_a1.csv'}")


if __name__ == "__main__":
    main()
