import csv
import datetime as dt
from pathlib import Path

import numpy as np


def clean_quotes(rows, forward=None, discount=None, max_rel_spread=0.5, stale_before=None):
    out, report = [], {"zero_bid": 0, "crossed": 0, "wide": 0, "stale": 0, "parity_outlier": 0, "kept": 0}
    for r in rows:
        bid, ask = float(r["bid"] or 0), float(r["ask"] or 0)
        if bid <= 0:
            report["zero_bid"] += 1
            continue
        if ask < bid:
            report["crossed"] += 1
            continue
        if (ask - bid) / (0.5 * (ask + bid)) > max_rel_spread:
            report["wide"] += 1
            continue
        if stale_before is not None and r.get("last_trade"):
            try:
                t = dt.datetime.strptime(r["last_trade"].split(" ")[0], "%m/%d/%Y").date()
                if t < stale_before:
                    report["stale"] += 1
                    continue
            except ValueError:
                pass
        out.append(r)
    if forward is not None and discount is not None:
        by_k = {}
        for r in out:
            by_k.setdefault(float(r["strike"]), {})[r["kind"]] = r
        bad = set()
        for k, q in by_k.items():
            if "C" in q and "P" in q:
                mid = lambda x: 0.5 * (float(x["bid"]) + float(x["ask"]))
                width = sum(float(q[s]["ask"]) - float(q[s]["bid"]) for s in "CP")
                if abs(mid(q["C"]) - mid(q["P"]) - discount * (forward - k)) > 2 * width:
                    bad.add(k)
        report["parity_outlier"] = 2 * len(bad)
        out = [r for r in out if float(r["strike"]) not in bad]
    report["kept"] = len(out)
    return out, report


def microprice(bid, ask, bid_size, ask_size):
    return (bid * ask_size + ask * bid_size) / (bid_size + ask_size)


def to_parquet(rows, path, snapshot_time):
    import pyarrow as pa
    import pyarrow.parquet as pq
    cols = {k: [r[k] for r in rows] for k in rows[0]}
    cols["snapshot_utc"] = [snapshot_time] * len(rows)
    for k in ("strike", "bid", "ask", "last"):
        if k in cols:
            cols[k] = [float(x or 0) for x in cols[k]]
    pq.write_table(pa.table(cols), path)


def read_parquet(path):
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


def snapshot_path(folder, root, expiry, when):
    return Path(folder) / root / f"{when:%Y%m%d}" / f"{root}_{expiry:%Y%m%d}_{when:%H%M}.parquet"


def chain_from_yfinance(option_chain, expiry):
    rows = []
    for kind, frame in (("C", option_chain.calls), ("P", option_chain.puts)):
        for rec in frame.to_dict("records"):
            rows.append({"contract": rec["contractSymbol"], "kind": kind, "strike": float(rec["strike"]), "bid": float(rec.get("bid") or 0),
                         "ask": float(rec.get("ask") or 0), "last": float(rec.get("lastPrice") or 0),
                         "last_trade": str(rec.get("lastTradeDate", "")), "volume": rec.get("volume"), "oi": rec.get("openInterest"),
                         "expiry": str(expiry)})
    return rows


def write_csv(rows, path):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
