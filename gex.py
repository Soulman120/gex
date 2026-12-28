#!/usr/bin/env python3
"""
================================================================================
 GEX — Dealer Gamma Exposure monitor
 BTC · XAUUSD · SP500 · NAS100 · ETH
================================================================================
 Shows WHERE dealers (option market makers) are forced to intervene:
   • POSITIVE gamma (price ABOVE flip) → dealers SELL rallies / BUY dips
     → price is DAMPENED → REVERSALS at the call/put walls, pinning.
   • NEGATIVE gamma (price BELOW flip) → dealers BUY rallies / SELL dips
     → price is ACCELERATED → breakouts run, walls break, trends extend.
   • FLIP (zero-gamma) = the exact level where dealer net gamma = 0 —
     the regime boundary. Breaks out of the flip start trends.

 Method (industry standard, cf. SqueezeMetrics / SpotGamma):
   GEX/strike = OI × gamma × multiplier × spot² × 0.01   (calls +, puts −)
   flip       = spot where Σ ± OI × gamma(spot) crosses zero

 Data (live, no keys needed):
   • BTC/ETH ....... Deribit public API (the crypto options venue; OI + mark IV)
   • SP500 ......... CBOE delayed SPY chain → converted to SPX points
   • NAS100 ........ CBOE delayed QQQ chain → converted to NDX points
   • XAUUSD ........ CBOE delayed GLD chain → converted to gold spot
   • spot ratios ... Yahoo Finance
   (CME blocks automated access without a licensed feed; SPY/QQQ/GLD are the
    standard proxy chains — same OCC open interest as the underlying market.)

 Usage:
   python gex.py                 # one-shot fetch + detailed CLI report
   python gex.py --view d0       # 0DTE only (T≤24h) · --view week = ≤7d
   python gex.py --serve         # web dashboard at http://127.0.0.1:8777
   python gex.py --json          # raw JSON
   python gex.py --serve --port 9000 --interval 120
================================================================================
"""

import argparse
import gzip
import json
import math
import re
import ssl
import sys
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# --------------------------------------------------------------------------- #
#  Config
# --------------------------------------------------------------------------- #

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")
SSL_CTX = ssl.create_default_context()

CBOE_HEADERS = {
    "User-Agent": UA,
    "Accept": "application/json, text/plain, */*",
    "Accept-Encoding": "gzip",
    "Referer": "https://www.cboe.com/",
    "Origin": "https://www.cboe.com",
    "Sec-Fetch-Site": "same-site",
    "Sec-Fetch-Mode": "cors",
    "Sec-Fetch-Dest": "empty",
}

YEAR = 365.0 * 24 * 3600
# minimum time-to-expiry kept (in years). 10 minutes: keeps 0DTE contracts
# all session long, drops only the final-minute gamma explosion.
MIN_T = 10.0 / (365 * 24 * 60)

# asset order as requested: btc, xauusd, sp500, nas100, ethereum
ASSETS = [
    dict(id="BTC",    name="Bitcoin",     kind="deribit", ccy="BTC",
         unit="USD",  yahoo=None,
         source="Deribit option chain (live OI + IV)"),
    dict(id="XAUUSD", name="Gold",        kind="cboe", sym="GLD",
         unit="USD",  yahoo=["XAUUSD=X", "GC=F"],
         source="CBOE GLD chain → gold spot levels"),
    dict(id="SP500",  name="S&P 500",     kind="cboe", sym="SPY",
         unit="SPX",  yahoo=["^SPX"],
         source="CBOE SPY chain → SPX levels"),
    dict(id="NAS100", name="Nasdaq 100",  kind="cboe", sym="QQQ",
         unit="NDX",  yahoo=["^NDX"],
         source="CBOE QQQ chain → NDX levels"),
    dict(id="ETH",    name="Ethereum",    kind="deribit", ccy="ETH",
         unit="USD",  yahoo=None,
         source="Deribit option chain (live OI + IV)"),
]

CBOE_RE = re.compile(r"^(.*?)(\d{6})([CP])(\d{8})$")
DERIBIT_RE = re.compile(r"^([A-Z]+)-(\d{1,2})([A-Z]{3})(\d{2})-(\d+(?:\.\d+)?)-([CP])$")
MONTHS = {m: i + 1 for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN",
     "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"])}


# --------------------------------------------------------------------------- #
#  HTTP helpers
# --------------------------------------------------------------------------- #

def http_json(url, headers=None, timeout=60, retries=2):
    hdrs = {"User-Agent": UA, "Accept": "application/json,*/*"}
    if headers:
        hdrs.update(headers)
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=hdrs)
            with urllib.request.urlopen(req, timeout=timeout, context=SSL_CTX) as r:
                raw = r.read()
                if r.headers.get("Content-Encoding") == "gzip":
                    raw = gzip.decompress(raw)
                return json.loads(raw)
        except Exception as e:                      # noqa: BLE001
            last = e
            if attempt < retries - 1:
                time.sleep(1.5 * (attempt + 1))
    raise last


# --------------------------------------------------------------------------- #
#  Black-Scholes gamma (used for the flip solve + all crypto greeks)
# --------------------------------------------------------------------------- #

_SQRT2PI = math.sqrt(2.0 * math.pi)


def bs_gamma(F, K, sigma, T):
    """Gamma of a forward-style option, per unit of underlying (1/$)."""
    if T <= 0 or sigma <= 0 or F <= 0 or K <= 0:
        return 0.0
    sT = sigma * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * sT * sT) / sT
    return math.exp(-0.5 * d1 * d1) / (_SQRT2PI * F * sT)


# --------------------------------------------------------------------------- #
#  Fetchers
# --------------------------------------------------------------------------- #

def sigma_from_gamma(gamma, S, T, F, K, iv_hint=0.0):
    """Implied vol that reproduces an exchange-published gamma.

    Anchors our revaluation curve (used for the flip solve) to the exact
    gamma numbers displayed from the chain — so regime badge, net $ gamma
    and flip level can never disagree because of model differences.
    Solves  phi(d1)/x = gamma*S  for x = sigma*sqrt(T).
    """
    if gamma <= 0 or T <= 0 or S <= 0 or K <= 0 or F <= 0:
        return 0.0
    target = gamma * S
    lnFK = math.log(F / K)

    def g(x):
        d1 = (lnFK + 0.5 * x * x) / x
        return math.exp(-0.5 * d1 * d1) / (_SQRT2PI * x) - target

    roots = []
    xs = [10 ** (-4 + 4.0 * i / 60.0) for i in range(61)]   # 1e-4 … 10
    px, pv = xs[0], g(xs[0])
    best_x, best_v = xs[0], pv
    for x in xs[1:]:
        v = g(x)
        if v > best_v:                                       # argmax fallback
            best_x, best_v = x, v
        if pv <= 0 <= v or v <= 0 <= pv:
            a, b = px, x
            for _ in range(36):                              # log-bisection
                m = math.sqrt(a * b)
                if g(a) * g(m) <= 0:
                    b = m
                else:
                    a = m
            roots.append(math.sqrt(a * b))
        px, pv = x, v
    if not roots:
        # Published gamma is unreachable by any BS vol (happens on some 0DTE
        # wings where exchange gamma > BS maximum). Return the sigma that gets
        # closest — find_flip normalizes to the published gamma at spot, so
        # spot-exactness is preserved either way; only the decay shape uses
        # this sigma.
        return max(0.005, min(5.0, best_x / math.sqrt(T)))
    sigmas = [max(0.005, min(5.0, r / math.sqrt(T))) for r in roots]
    if iv_hint > 0:
        return min(sigmas, key=lambda s: abs(s - iv_hint))
    return min(sigmas)


def fetch_cboe(sym):
    """Full option chain from CBOE delayed quotes (includes OI + greeks)."""
    url = f"https://cdn.cboe.com/api/global/delayed_quotes/options/{sym}.json"
    j = http_json(url, headers=CBOE_HEADERS, timeout=90, retries=3)
    d = j["data"]
    spot = float(d.get("current_price") or 0)
    now = time.time()
    opts = []
    for o in d.get("options", []):
        m = CBOE_RE.match(o.get("option", ""))
        if not m:
            continue
        _, ymd, cp, kraw = m.groups()
        oi = o.get("open_interest") or 0
        gamma = o.get("gamma") or 0
        if oi <= 0 or not gamma:
            continue
        try:
            exp = datetime(2000 + int(ymd[0:2]), int(ymd[2:4]), int(ymd[4:6]),
                           21, 0, tzinfo=timezone.utc)
        except ValueError:
            continue
        T = (exp.timestamp() - now) / YEAR
        if T <= MIN_T:                 # skip already-expired (10-min floor)
            continue
        iv = o.get("iv") or 0
        # anchor revaluation sigma to CBOE's published gamma (falls back to iv)
        sigma = sigma_from_gamma(float(gamma), spot, T, spot,
                                 float(int(kraw) / 1000.0),
                                 float(iv) if iv > 0 else 0.0)
        if sigma <= 0 and iv > 0:
            sigma = float(iv)
        opts.append(dict(
            k=float(int(kraw) / 1000.0),
            cp=1 if cp == "C" else -1,
            oi=float(oi),
            gamma=float(gamma),          # per share, $
            sigma=sigma,
            T=T,
            F0=spot,
            exp=exp.strftime("%Y-%m-%d"),
        ))
    return dict(spot=spot, opts=opts, raw_count=len(d.get("options", [])))


def fetch_deribit(ccy):
    """Option book summary from Deribit: OI + mark IV; gamma computed via BS."""
    url = ("https://www.deribit.com/api/v2/public/get_book_summary_by_currency"
           f"?currency={ccy}&kind=option")
    j = http_json(url, timeout=60, retries=3)
    idx_url = f"https://www.deribit.com/api/v2/public/get_index_price?index_name={ccy.lower()}_usd"
    try:
        spot = float(http_json(idx_url, timeout=30, retries=2)["result"]["index_price"])
    except Exception:                                    # noqa: BLE001
        spot = 0.0
    now = time.time()
    opts = []
    for o in j.get("result", []):
        m = DERIBIT_RE.match(o.get("instrument_name", ""))
        if not m:
            continue
        _, dd, mon, yy, kraw, cp = m.groups()
        oi = o.get("open_interest") or 0
        iv = o.get("mark_iv") or 0
        if oi <= 0 or iv <= 0:
            continue
        try:
            exp = datetime(2000 + int(yy), MONTHS[mon], int(dd),
                           8, 0, tzinfo=timezone.utc)     # Deribit 08:00 UTC
        except (ValueError, KeyError):
            continue
        T = (exp.timestamp() - now) / YEAR
        if T <= MIN_T:
            continue
        F = float(o.get("underlying_price") or spot or 0)
        if F <= 0:
            F = spot
        sigma = float(iv) / 100.0
        opts.append(dict(
            k=float(kraw),
            cp=1 if cp == "C" else -1,
            oi=float(oi),
            gamma=bs_gamma(F, float(kraw), sigma, T),     # per contract, 1/$
            sigma=sigma,
            T=T,
            F0=F,
            exp=exp.strftime("%Y-%m-%d"),
        ))
    if spot <= 0 and opts:                               # fallback
        spot = opts[0]["F0"]
    return dict(spot=spot, opts=opts, raw_count=len(j.get("result", [])))


def yahoo_spot(symbol):
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/"
           f"{urllib.parse.quote(symbol)}?range=1d&interval=5m")
    j = http_json(url, timeout=30, retries=2)
    return float(j["chart"]["result"][0]["meta"]["regularMarketPrice"])


# --------------------------------------------------------------------------- #
#  GEX engine
# --------------------------------------------------------------------------- #

def _nice_step(raw):
    """Round a raw bin size to 1/2/2.5/5 × 10^n."""
    if raw <= 0:
        return 1.0
    e = math.floor(math.log10(raw))
    for mult in (1, 2, 2.5, 5, 10):
        s = mult * 10 ** e
        if s >= raw:
            return s
    return 10 ** (e + 1)


def find_flip(opts, S0):
    """Spot where dealer net gamma = 0 (gamma re-valued at each candidate spot).

    opts: list of dicts with k, cp(+1/-1), oi, sigma, T, F0, gamma
    Every contract is normalized to the exchange-published gamma at the
    current spot:  g(S) = gamma_pub * bs(S) / bs(S0).  Hence net(S0) here is
    *exactly* the displayed net $ gamma (same sign, same numbers) — the flip
    and regime can never disagree with the on-screen total, even when the
    published gamma is unreachable by any Black-Scholes vol (0DTE wings).
    Only the decay/growth shape away from spot comes from BS.
    """
    if not opts or S0 <= 0:
        return None
    rows = []
    for o in opts:
        if o["sigma"] <= 0 or o["T"] <= 0 or o["oi"] <= 0 or o["gamma"] <= 0:
            continue
        g0 = bs_gamma(o["F0"], o["k"], o["sigma"], o["T"])
        if g0 <= 0:
            continue                    # BS underflow; contributed ~0 anyway
        rows.append([o["oi"] * o["gamma"] / g0, o["sigma"], o["T"],
                     o["F0"], o["cp"], o["k"]])
    if not rows:
        return None

    sqrt2pi = _SQRT2PI

    def net(S):
        r = S / S0
        total = 0.0
        for oi, sig, T, F0, cp, K in rows:
            F = F0 * r
            sT = sig * math.sqrt(T)
            d1 = (math.log(F / K) + 0.5 * sT * sT) / sT
            g = math.exp(-0.5 * d1 * d1) / (sqrt2pi * F * sT)
            total += cp * oi * g
        return total * S * S

    xs = [S0 * (0.70 + 0.60 * i / 120.0) for i in range(121)]
    px, pv = xs[0], net(xs[0])
    best = None
    for x in xs[1:]:
        v = net(x)
        if pv * v < 0:
            a, b, va, vb = px, x, pv, v
            for _ in range(28):
                m = (a + b) * 0.5
                vm = net(m)
                if va * vm <= 0:
                    b, vb = m, vm
                else:
                    a, va = m, vm
            cross = (a + b) * 0.5
            if best is None or abs(cross - S0) < abs(best - S0):
                best = cross
        px, pv = x, v
    return best


def build_asset(cfg, chain, ratio, display_spot, unit_note=None, view="total"):
    """Full analysis for one asset. Levels are returned in DISPLAY units
    (index/spot points the trader watches); greeks come from the proxy chain.
    view: 'total' = all expiries · 'd0' = T≤24h · 'week' = T≤7d"""
    S0 = chain["spot"]
    opts = chain["opts"]
    if S0 <= 0 or not opts:
        raise ValueError("empty chain")
    # NOTE: T is annualized (Black-Scholes years) — 1 day = 1/365
    if view == "d0":
        opts = [o for o in opts if o["T"] <= 1.0 / 365.0]
    elif view == "week":
        opts = [o for o in opts if o["T"] <= 7.0 / 365.0]
    if not opts:
        src = cfg["source"] + (f" · {unit_note}" if unit_note else "")
        return dict(id=cfg["id"], name=cfg["name"], view=view, empty=True,
                    msg=(f"No open interest expiring in this window "
                         f"({'T ≤ 24h' if view == 'd0' else 'T ≤ 7d'}) — "
                         f"nothing to measure on this chain."),
                    source=src, unit=cfg["unit"], spot_str="n/a",
                    regime="UNKNOWN", regime_label="NO DATA", readout=[
                        f"No expiries in the selected window on this chain — "
                        f"switch back to TOTAL."])

    mult = 100.0 if cfg["kind"] == "cboe" else 1.0   # shares/contract

    # ---- per-strike gamma exposure ($ per 1% move), calls + / puts − ------- #
    strikes = {}
    for o in opts:
        gex = o["oi"] * o["gamma"] * mult * S0 * S0 * 0.01 * o["cp"]
        s = strikes.get(o["k"])
        if s is None:
            s = strikes[o["k"]] = dict(k=o["k"], net=0.0, c=0.0, p=0.0, oi=0.0)
        s["net"] += gex
        s["oi"] += o["oi"]
        if o["cp"] > 0:
            s["c"] += gex
        else:
            s["p"] += gex

    ordered = sorted(strikes.values(), key=lambda r: r["k"])
    net_gex = sum(r["net"] for r in ordered)

    # ---- flip (zero-gamma) ------------------------------------------------- #
    flip_native = find_flip(opts, S0)

    # ---- walls: biggest CALL gamma / biggest PUT gamma, within ±15% -------- #
    band = [r for r in ordered if 0.85 * S0 <= r["k"] <= 1.15 * S0] or ordered
    cw_row = max(band, key=lambda r: r["c"])
    pw_row = min(band, key=lambda r: r["p"])
    cw = cw_row["k"] if cw_row["c"] > 0 else None
    pw = pw_row["k"] if pw_row["p"] < 0 else None

    # ---- open interest ----------------------------------------------------- #
    oi_call = sum(o["oi"] for o in opts if o["cp"] > 0)
    oi_put = sum(o["oi"] for o in opts if o["cp"] < 0)

    # ---- display units (index / spot points) ------------------------------- #
    R = ratio
    spot_d = display_spot if display_spot else S0 * R
    flip_d = flip_native * R if flip_native else None
    cw_d = cw * R if cw else None
    pw_d = pw * R if pw else None

    def pct(level):                       # distance from spot, in %
        return (level - spot_d) / spot_d * 100.0

    # ---- regime ------------------------------------------------------------ #
    if flip_d is None:
        regime = "UNKNOWN"
    elif abs(flip_d - spot_d) / spot_d < 0.003:
        regime = "TRANSITION"
    elif spot_d > flip_d:
        regime = "POSITIVE"
    else:
        regime = "NEGATIVE"

    # ---- nearest dealer intervention zone ---------------------------------- #
    zone = None
    if cw_d is not None and pw_d is not None:
        zone = ("CALL", cw_d, pct(cw_d)) if abs(pct(cw_d)) <= abs(pct(pw_d)) \
            else ("PUT", pw_d, pct(pw_d))
    elif cw_d is not None:
        zone = ("CALL", cw_d, pct(cw_d))
    elif pw_d is not None:
        zone = ("PUT", pw_d, pct(pw_d))

    # ---- chart bins (±12% of spot, nice step) ------------------------------ #
    lo = S0 * 0.88
    hi = S0 * 1.12
    step = _nice_step((hi - lo) / 48.0)
    bin_lo = math.floor(lo / step) * step
    n_bins = int((hi - bin_lo) / step) + 1
    bins = [dict(lo=bin_lo + i * step, gex=0.0) for i in range(n_bins)]
    for r in ordered:
        if lo <= r["k"] < hi:
            idx = int((r["k"] - bin_lo) / step)
            if 0 <= idx < n_bins:
                bins[idx]["gex"] += r["net"]
    cum = 0.0
    for b in bins:
        cum += b["gex"]
        b["cum"] = cum
        mid = (b["lo"] + step / 2) * R          # labels in display units
        b["label"] = f"{mid:,.0f}" if step * R >= 1 else f"{mid:,.2f}"

    # ---- top strikes & expiry breakdown ------------------------------------ #
    top = sorted(band, key=lambda r: -abs(r["net"]))[:10]

    by_exp = {}
    for o in opts:
        e = by_exp.get(o["exp"])
        gex = o["oi"] * o["gamma"] * mult * S0 * S0 * 0.01 * o["cp"]
        if e is None:
            by_exp[o["exp"]] = dict(exp=o["exp"], gex=gex, oi=o["oi"])
        else:
            e["gex"] += gex
            e["oi"] += o["oi"]
    expiries = sorted(by_exp.values(), key=lambda r: r["exp"])
    gross_gex = sum(abs(e["gex"]) for e in expiries) or 1.0

    # ---- readout (the plain-English "where dealers come in" --------------- #
    #      text — single source of truth for CLI *and* dashboard) ------------ #
    flip_txt = _fnum(flip_d) if flip_d else "n/a"
    cw_txt = _fnum(cw_d) if cw_d else "n/a"
    pw_txt = _fnum(pw_d) if pw_d else "n/a"
    readout = []

    if regime == "POSITIVE":
        readout.append(
            "Dealers are LONG gamma (price above flip): they SELL rallies and "
            "BUY dips → price is DAMPENED. Expect REVERSALS at the walls and "
            "pinning — breakouts above the call wall tend to fail.")
    elif regime == "NEGATIVE":
        readout.append(
            "Dealers are SHORT gamma (price below flip): they BUY rallies and "
            "SELL dips → price is ACCELERATED. Expect runs THROUGH the walls, "
            "stop-hunts and trend continuation until the flip is reclaimed.")
    elif regime == "TRANSITION":
        readout.append(
            "Price is sitting ON the flip: dealer hedging flow ≈ 0 — this is "
            "the maximum-uncertainty point where breakouts initiate. First "
            "sustained move away from the flip picks the regime.")
    else:
        readout.append("Zero-gamma flip not found in the searched range.")

    if view == "d0":
        readout.insert(1, "0DTE window: this gamma DECAYS to zero at expiry — "
                          "strongest at the open, gone by the close (charm). "
                          "Levels move fast; re-check every hour.")
    elif view == "week":
        readout.insert(1, "Window: expiries ≤ 7 days — the fast gamma that "
                          "dominates this week's price action.")

    if flip_d is not None:
        side = "above" if flip_d > spot_d else "below"
        readout.append(
            f"Flip (zero-gamma): {flip_txt} — {abs(pct(flip_d)):.2f}% {side} "
            f"spot. Crossing it switches dealers between reverse-mode and "
            f"accelerate-mode.")
    if cw_d is not None:
        act = ("dealers SELL into strength here → reversal / pin zone"
               if regime != "NEGATIVE"
               else "dealers' hedging ADDS to upside → breakout fuel")
        readout.append(
            f"Call wall {cw_txt} ({pct(cw_d):+.2f}%): biggest dealer call "
            f"gamma — {act}.")
    if pw_d is not None:
        act = ("dealers BUY into weakness here → bounce / pin zone"
               if regime != "NEGATIVE"
               else "dealers' hedging ADDS to downside → acceleration lower")
        readout.append(
            f"Put wall {pw_txt} ({pct(pw_d):+.2f}%): biggest dealer put "
            f"gamma — {act}.")
    if zone:
        readout.append(
            f"→ Nearest dealer intervention zone: {zone[0]} WALL at "
            f"{_fnum(zone[1])} ({zone[2]:+.2f}%).")

    return dict(
        id=cfg["id"],
        name=cfg["name"],
        view=view,
        source=cfg["source"] + (f" · {unit_note}" if unit_note else ""),
        unit=cfg["unit"],
        # display strings (dashboard + CLI share these)
        spot_str=_fnum(spot_d),
        regime=regime,
        regime_label={
            "POSITIVE": "POSITIVE · reverse",
            "NEGATIVE": "NEGATIVE · accelerate",
            "TRANSITION": "AT FLIP · breakout",
            "UNKNOWN": "UNKNOWN",
        }[regime],
        flip_str=flip_txt,
        flip_pct_str=(f"{pct(flip_d):+.2f}%" if flip_d else "n/a"),
        cw_str=cw_txt,
        cw_pct_str=(f"{pct(cw_d):+.2f}%" if cw_d else "n/a"),
        pw_str=pw_txt,
        pw_pct_str=(f"{pct(pw_d):+.2f}%" if pw_d else "n/a"),
        gex_str=_fusd(net_gex),
        pc_str=(f"{oi_call / oi_put:.2f}" if oi_put else "∞"),
        oi_str=f"{oi_call + oi_put:,.0f}",
        readout=readout,
        # numbers for charts
        spot_native=S0,
        flip_native=flip_native,
        bin_step=step * R,
        bins=[dict(label=b["label"], gex=b["gex"], cum=b["cum"]) for b in bins],
        vlines=[dict(v=spot_d, color="#ffffff", label=f"SPOT {_fnum(spot_d)}", dash=[])]
               + ([dict(v=flip_d, color="#ff9800",
                        label=f"FLIP {flip_txt}", dash=[6, 4])] if flip_d else [])
               + ([dict(v=cw_d, color="#ff5252",
                        label=f"CALL WALL {cw_txt}", dash=[3, 3])] if cw_d else [])
               + ([dict(v=pw_d, color="#00e676",
                        label=f"PUT WALL {pw_txt}", dash=[3, 3])] if pw_d else []),
        top_strikes=[dict(k_str=_fnum(r["k"] * R),
                          c_str=_fusd(r["c"]),
                          p_str=_fusd(r["p"]),
                          net_str=_fusd(r["net"]),
                          oi_str=f"{r['oi']:,.0f}") for r in top],
        expiries=[dict(exp=r["exp"],
                       gex_str=_fusd(r["gex"]),
                       oi_str=f"{r['oi']:,.0f}",
                       share_str=f"{abs(r['gex']) / gross_gex * 100:.0f}%")
                  for r in expiries],
        # raw numbers for CLI
        _spot=spot_d, _flip=flip_d, _cw=cw_d, _pw=pw_d,
        _net_gex=net_gex, _pc=oi_call / oi_put if oi_put else float("inf"),
        _oi=oi_call + oi_put, _readout=readout,
        _top=[(r["k"] * R, r["c"], r["p"], r["net"], r["oi"]) for r in top],
    )


# --------------------------------------------------------------------------- #
#  Formatting
# --------------------------------------------------------------------------- #

def _fnum(v):
    if v is None:
        return "n/a"
    if abs(v) >= 10000:
        return f"{v:,.0f}"
    if abs(v) >= 100:
        return f"{v:,.1f}"
    return f"{v:,.2f}"


def _fusd(v):
    a = abs(v)
    sign = "-" if v < 0 else ""
    if a >= 1e9:
        return f"{sign}${a / 1e9:,.2f}B"
    if a >= 1e6:
        return f"{sign}${a / 1e6:,.1f}M"
    if a >= 1e3:
        return f"{sign}${a / 1e3:,.1f}K"
    return f"{sign}${a:,.0f}"


# --------------------------------------------------------------------------- #
#  Fetch + build everything
# --------------------------------------------------------------------------- #

def _fetch_asset(cfg):
    """Fetch raw chain + spot ratio (the expensive part, done once per cycle)."""
    try:
        if cfg["kind"] == "deribit":
            chain = fetch_deribit(cfg["ccy"])
            ratio, display_spot, note = 1.0, chain["spot"], None
        else:
            chain = fetch_cboe(cfg["sym"])
            ratio, display_spot, note = 1.0, None, None
            for sym in (cfg.get("yahoo") or []):
                try:
                    ys = yahoo_spot(sym)
                    if ys and chain["spot"] > 0:
                        ratio, display_spot = ys / chain["spot"], ys
                        break
                except Exception:                        # noqa: BLE001
                    continue
            if display_spot is None:                     # yahoo failed → native
                display_spot = chain["spot"]
                note = f"native {cfg['sym']} units (spot feed offline)"
        return dict(cfg=cfg, chain=chain, ratio=ratio, spot=display_spot,
                    note=note)
    except Exception as e:                               # noqa: BLE001
        return dict(cfg=cfg, error=f"{type(e).__name__}: {e}")


VIEWS = ("total", "d0", "week")


def compute_all(views=VIEWS):
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=5) as ex:
        fetched = list(ex.map(_fetch_asset, ASSETS))
    assets = []
    for f in fetched:
        cfg = f["cfg"]
        if f.get("error"):
            assets.append(dict(id=cfg["id"], name=cfg["name"], error=f["error"]))
            continue
        vmap = {}
        for v in views:
            try:
                vmap[v] = build_asset(cfg, f["chain"], f["ratio"], f["spot"],
                                      f.get("note"), view=v)
            except Exception as e:                       # noqa: BLE001
                vmap[v] = dict(id=cfg["id"], name=cfg["name"], view=v,
                               error=f"{type(e).__name__}: {e}")
        assets.append(dict(id=cfg["id"], name=cfg["name"], views=vmap))
    return dict(updated=time.time(),
                elapsed=round(time.time() - t0, 1),
                views=list(views),
                assets=assets)


# --------------------------------------------------------------------------- #
#  Cache + background refresher
# --------------------------------------------------------------------------- #

class Store:
    def __init__(self, interval):
        self.interval = interval
        self.data = None
        self.lock = threading.Lock()
        self.refreshing = False

    def refresh(self, force=False):
        with self.lock:
            if self.refreshing:
                return
            if (not force and self.data
                    and time.time() - self.data["updated"] < self.interval):
                return
            self.refreshing = True
        try:
            self.data = compute_all()
        except Exception as e:                           # noqa: BLE001
            if not self.data:
                self.data = dict(updated=time.time(), error=str(e), assets=[])
        finally:
            with self.lock:
                self.refreshing = False

    def worker(self):
        while True:
            self.refresh()
            time.sleep(max(self.interval, 30))


# --------------------------------------------------------------------------- #
#  HTTP server
# --------------------------------------------------------------------------- #

def make_handler(store, html_path):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body, ctype="application/json; charset=utf-8"):
            data = body if isinstance(body, bytes) else body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):                                # noqa: N802
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                try:
                    self._send(200, html_path.read_bytes(), "text/html; charset=utf-8")
                except FileNotFoundError:
                    self._send(500, '{"error":"dashboard.html not found"}')
            elif path == "/chart.umd.min.js":
                try:
                    self._send(200, html_path.with_name("chart.umd.min.js").read_bytes(),
                               "application/javascript; charset=utf-8")
                except FileNotFoundError:
                    self._send(404, '{"error":"chart lib not found"}')
            elif path == "/api/gex":
                d = store.data
                if d is None:
                    self._send(200, json.dumps(
                        dict(status="loading", refreshing=store.refreshing)))
                else:
                    self._send(200, json.dumps(d, ensure_ascii=False))
            elif path == "/api/refresh":
                threading.Thread(target=store.refresh, kwargs=dict(force=True),
                                 daemon=True).start()
                self._send(200, json.dumps(dict(status="refreshing")))
            else:
                self._send(404, '{"error":"not found"}')

        def log_message(self, *a):                       # quiet
            pass

    return Handler


# --------------------------------------------------------------------------- #
#  CLI report
# --------------------------------------------------------------------------- #

def cli_report(data, view="total"):
    vname = {"total": "TOTAL · all expiries",
             "d0": "0DTE · T ≤ 24h",
             "week": "WEEK · T ≤ 7d"}[view]

    def V(a):
        """view dict for this asset, or None"""
        if a.get("error"):
            return None
        return a.get("views", {}).get(view)

    ts = datetime.fromtimestamp(data["updated"]).strftime("%Y-%m-%d %H:%M:%S")
    print()
    print("=" * 100)
    print(f"  DEALER GAMMA EXPOSURE (GEX)      view: {vname:<22} "
          f"updated {ts}   fetch {data.get('elapsed', '?')}s")
    print("=" * 100)
    hdr = (f"{'ASSET':<9}{'SPOT':>12}  {'REGIME':<20}{'FLIP (dist)':>20}"
           f"{'CALL WALL (+%)':>22}{'PUT WALL (-%)':>21}{'NET $GAMMA/1%':>15}")
    print(hdr)
    print("-" * 100)
    for a in data["assets"]:
        if a.get("error"):
            print(f"{a['id']:<9}  !! fetch failed: {a['error']}")
            continue
        v = V(a)
        if v is None or v.get("error"):
            print(f"{a['id']:<9}  !! {((v or {}).get('error') or 'view missing')}")
            continue
        if v.get("empty"):
            print(f"{a['id']:<9}{'—':>12}  {'NO EXPIRIES IN WINDOW':<20}")
            continue
        flip = (f"{v['flip_str']} ({v['flip_pct_str']})"
                if v["flip_str"] != "n/a" else "n/a")
        print(f"{a['id']:<9}{v['spot_str']:>12}  {v['regime_label']:<20}"
              f"{flip:>20}"
              f"{v['cw_str'] + ' ' + v['cw_pct_str']:>22}"
              f"{v['pw_str'] + ' ' + v['pw_pct_str']:>21}"
              f"{v['gex_str']:>15}")
    print("-" * 100)
    print("  POSITIVE = dealers long gamma → dampen/REVERSE at walls   |"
          "   NEGATIVE = dealers short gamma → ACCELERATE through walls")
    print()

    # regime across all three views — total vs 0DTE at a glance
    print(f"  {'REGIME BY VIEW':<26}{'TOTAL (all)':<24}"
          f"{'0DTE (≤24h)':<24}{'WEEK (≤7d)':<24}")
    print("  " + "-" * 96)
    for a in data["assets"]:
        if a.get("error"):
            print(f"  {a['id']:<24}{'fetch failed':<24}")
            continue
        cells = []
        for v in VIEWS:
            vv = a.get("views", {}).get(v)
            if vv is None:
                cells.append("n/a")
            elif vv.get("error"):
                cells.append("err")
            elif vv.get("empty"):
                cells.append("— none —")
            else:
                cells.append(vv["regime_label"])
        print(f"  {a['id']:<24}{cells[0]:<24}{cells[1]:<24}{cells[2]:<24}")
    print()

    for a in data["assets"]:
        if a.get("error"):
            continue
        v = V(a)
        if v is None or v.get("error") or v.get("empty"):
            continue
        print(f"  ┌─ {a['id']} · {a['name']} · {vname}")
        print(f"  │  [{v['source']}]")
        print(f"  │  spot {v['spot_str']}   P/C OI {v['pc_str']}   "
              f"chain OI {v['oi_str']}")
        for line in v["readout"]:
            print(f"  │  • {line}")
        print(f"  │  {'STRIKE':>10}{'CALL $G':>14}{'PUT $G':>14}{'NET $G':>14}{'OI':>12}")
        for t in v["top_strikes"][:6]:
            print(f"  │  {t['k_str']:>10}{t['c_str']:>14}{t['p_str']:>14}"
                  f"{t['net_str']:>14}{t['oi_str']:>12}")
        print(f"  └{'─' * 95}")
        print()


# --------------------------------------------------------------------------- #
#  main
# --------------------------------------------------------------------------- #

def main():
    for stream in (sys.stdout, sys.stderr):        # Windows console safety
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:                           # noqa: BLE001
            pass
    ap = argparse.ArgumentParser(description="Dealer gamma exposure (GEX) monitor")
    ap.add_argument("--serve", action="store_true", help="run web dashboard")
    ap.add_argument("--port", type=int, default=8777, help="dashboard port")
    ap.add_argument("--interval", type=int, default=120,
                    help="auto-refresh seconds (serve mode)")
    ap.add_argument("--json", action="store_true", help="dump raw JSON")
    ap.add_argument("--view", choices=["total", "d0", "week"], default="total",
                    help="expiry window: total=all, d0=0DTE(≤24h), week=≤7d")
    ap.add_argument("--host", default="127.0.0.1", help="bind address")
    args = ap.parse_args()

    if args.serve:
        store = Store(args.interval)
        threading.Thread(target=store.worker, daemon=True).start()
        html = __import__("pathlib").Path(__file__).with_name("dashboard.html")
        handler = make_handler(store, html)
        srv = ThreadingHTTPServer((args.host, args.port), handler)
        print(f"\n  GEX dashboard → http://{args.host}:{args.port}"
              f"   (auto-refresh every {args.interval}s, Ctrl+C to stop)\n")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            print("\n  bye")
        return

    data = compute_all()
    if args.json:
        print(json.dumps(data, indent=2, ensure_ascii=False))
    else:
        cli_report(data, args.view)


if __name__ == "__main__":
    main()
