import argparse
import datetime as dt
from pathlib import Path

from edlab.market.pipeline import chain_from_yfinance, snapshot_path, to_parquet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", default="^SPX")
    ap.add_argument("--root", default="SPX")
    ap.add_argument("--max-expiries", type=int, default=12)
    ap.add_argument("--out", default="data/chains")
    args = ap.parse_args()
    import yfinance as yf
    tk = yf.Ticker(args.ticker)
    now = dt.datetime.now(dt.timezone.utc)
    for e in tk.options[: args.max_expiries]:
        expiry = dt.date.fromisoformat(e)
        rows = chain_from_yfinance(tk.option_chain(e), expiry)
        if not rows:
            continue
        path = snapshot_path(args.out, args.root, expiry, now)
        path.parent.mkdir(parents=True, exist_ok=True)
        to_parquet(rows, path, now.isoformat())
        print(path, len(rows))


if __name__ == "__main__":
    main()
