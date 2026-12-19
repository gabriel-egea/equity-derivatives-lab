import csv
from pathlib import Path

import numpy as np

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"


def _date_int(s):
    s = s.strip()
    return int(s.replace("-", "")[:8])


def load_series(name, column="close", folder=RAW):
    path = Path(folder) / (name if name.endswith(".csv") else f"{name}.csv")
    dates, values = [], []
    with open(path) as fh:
        for row in csv.DictReader(fh):
            v = row.get(column)
            if v in (None, "", "null", "None"):
                continue
            try:
                x = float(v)
            except ValueError:
                continue
            if not np.isfinite(x):
                continue
            dates.append(_date_int(row["date"]))
            values.append(x)
    d = np.array(dates)
    order = np.argsort(d, kind="stable")
    d, v = d[order], np.array(values)[order]
    keep = np.concatenate([d[1:] != d[:-1], [True]])
    return d[keep], v[keep]


def align(*series):
    common = series[0][0]
    for d, _ in series[1:]:
        common = np.intersect1d(common, d)
    out = [common]
    for d, v in series:
        idx = np.searchsorted(d, common)
        out.append(v[idx])
    return out


def load_dividends(name, folder=RAW):
    dates, amounts = [], []
    with open(Path(folder) / f"{name}_dividends.csv") as fh:
        for row in csv.DictReader(fh):
            dates.append(_date_int(row["ex_date"]))
            amounts.append(float(row["amount"]))
    return np.array(dates), np.array(amounts)
