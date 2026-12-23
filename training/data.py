"""Download adjusted daily closes for the training universe.

    python training/data.py

The dashboard trades five stocks, all of them winners of the last decade.
Training only on those teaches "hold what went up", so the policy trains on
random groups of five drawn from a wider universe, picked to include companies
that stagnated or fell (GE, C, INTC, F, T, ...) and starting before 2008.
"""

from pathlib import Path

import pandas as pd
import yfinance as yf

DATA = Path(__file__).parent / "data"
PRICES = DATA / "closes.csv"

#: Alphabetical, the order the policy has always been trained in.
CORE = ["AAPL", "AMZN", "GOOGL", "MSFT", "NVDA"]

UNIVERSE = CORE + (
    "ADBE AMAT AMD CSCO EBAY HPQ IBM INTC MU ORCL QCOM TXN XRX "  # technology
    "AIG AXP BAC C GS JPM MS USB WFC "  # financials
    "ABT AMGN BMY CVS JNJ LLY MRK PFE UNH "  # health care
    "COP CVX HAL SLB XOM "  # energy
    "BA CAT DE F FDX GE HON LUV MMM UPS "  # industrials
    "CL COST HD KO MCD MO NKE PEP PG SBUX TGT WMT "  # consumer
    "CMCSA DIS T VZ "  # communication
    "AA DOW DUK FCX NEM NUE SO"  # materials and utilities
).split()

#: Trading days a stock may lack inside its own history before it is dropped.
MAX_GAPS = 5


def load() -> pd.DataFrame:
    """Closes by date. A stock is empty before its first trading day."""
    return pd.read_csv(PRICES, index_col="Date", parse_dates=True)


def main() -> None:
    raw = yf.download(UNIVERSE, start="2003-01-01", auto_adjust=True, progress=False)
    closes = raw["Close"].reindex(columns=UNIVERSE)

    # Trading days are the days most of the market has a price for. A single
    # date that Yahoo has not published yet is left out for everyone.
    closes = closes[closes.notna().sum(axis=1) > 0.8 * closes.notna().any().sum()]
    closes = closes[closes[CORE[0]].notna()]

    dropped = {}
    for ticker in UNIVERSE:
        own = closes[ticker].loc[closes[ticker].first_valid_index() :]
        gaps = int(own.isna().sum()) if len(own) else -1
        if gaps < 0 or gaps > MAX_GAPS or (own <= 0).any():
            dropped[ticker] = gaps
    missing_core = set(CORE) & set(dropped)
    if missing_core:
        raise SystemExit(f"Core tickers unusable: {missing_core}")

    closes = closes.drop(columns=list(dropped)).ffill(limit=MAX_GAPS)
    DATA.mkdir(exist_ok=True)
    closes.index.name = "Date"
    closes.to_csv(PRICES)
    print(
        f"{len(closes)} days, {closes.index[0].date()} to {closes.index[-1].date()}, "
        f"{closes.shape[1]} stocks, dropped {dropped}"
    )


if __name__ == "__main__":
    main()
