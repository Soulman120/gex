# ⚡ Dealer GEX — live gamma exposure dashboard

Gamma exposure monitor for **BTC · XAUUSD · SP500 · NAS100 · ETH** — shows
where market makers are forced to act (flip / walls, acceleration vs reversal).

**Live site:** https://YOUR-USERNAME.github.io/gex/

## How it works

- `index.html` — the dashboard (static; loads `data.json`)
- `gex.py` — the engine: fetches Deribit + CBOE + Yahoo, computes GEX/flip/walls
- `.github/workflows/refresh.yml` — GitHub Action that re-runs `gex.py`
  every 10 minutes and commits the fresh `data.json`

Data sources: Deribit (BTC/ETH), CBOE SPY/QQQ/GLD chains (equities/gold),
Yahoo Finance (index spots). Dealer positions are inferred from
exchange-published option open interest — the standard GEX methodology.

## Local use (full live server)

```
python gex.py            # CLI report
python gex.py --serve    # local dashboard at http://127.0.0.1:8777
```

## Updating the site

Edit files here and `git push` — the site redeploys automatically.
Data refreshes on its own every 10 minutes.

Not investment advice — delayed exchange data.
