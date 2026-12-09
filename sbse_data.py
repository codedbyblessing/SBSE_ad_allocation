"""Real-data calibration for the realism prior.

Sources
  * nflverse play-by-play (nflfastR data, via the `nflreadpy` or `nfl_data_py` package):
      real end-of-quarter score margins and overtime rate for NFL playoff games / Super Bowls.
  * TidyTuesday 2021-03-02 Super Bowl ads (10 brands, 2000-2020):
      how often competing brands of the same category advertise in the same game -> conflict gene.
  * Optional: iPinYou impression logs or Criteo attribution data -> relative spread of advertiser prices.
Everything is written to calibration.json, which sbse_core.set_event() reads.
"""
import json, os
import numpy as np
import pandas as pd

CAL_FILE = "calibration.json"
TIDY_ADS_URL = ("https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/"
                "data/2021/2021-03-02/youtube.csv")
BRAND_CATEGORY = {   # TidyTuesday's 10 brands -> our inventory categories
    "Toyota": "auto", "Hynudai": "auto", "Hyundai": "auto", "Kia": "auto",
    "Bud Light": "beer", "Budweiser": "beer", "Coca-Cola": "soda", "Pepsi": "soda",
    "Doritos": "snacks", "E-Trade": "finance", "NFL": "league",
}
BRAND_PARENT = {     # exclusivity protects against *competitors*; sister brands are not a conflict
    "Hynudai": "Hyundai Motor Group", "Hyundai": "Hyundai Motor Group", "Kia": "Hyundai Motor Group",
    "Bud Light": "AB InBev", "Budweiser": "AB InBev", "Pepsi": "PepsiCo", "Doritos": "PepsiCo",
}


def load_calibration():
    return json.load(open(CAL_FILE)) if os.path.exists(CAL_FILE) else {}


def save_calibration(cal):
    json.dump(cal, open(CAL_FILE, "w"), indent=1)


# ---------------- nflverse ----------------
def load_nflverse_pbp(seasons):
    """Play-by-play with the few columns we need, via nflreadpy (current) or nfl_data_py (legacy)."""
    cols = ["game_id", "play_id", "season", "season_type", "week", "qtr",
            "total_home_score", "total_away_score"]
    try:
        import nflreadpy as nfl
    except ImportError:
        nfl = None
    if nfl is not None:                         # needs: pip install nflreadpy pyarrow
        parts = []
        for s in seasons:                       # one season at a time keeps memory low
            df = nfl.load_pbp([s])
            df = df.select(cols).to_pandas() if hasattr(df, "select") else df[cols]
            parts.append(df[df["season_type"] == "POST"])
        return pd.concat(parts, ignore_index=True)
    else:
        import nfl_data_py as nfl
        df = nfl.import_pbp_data(list(seasons), columns=cols, downcast=True)
        return df[cols]


def quarter_margins(pbp, only_super_bowl=False):
    """One row per game: |score margin| at the end of Q1..Q4, plus whether it went to overtime."""
    d = pbp[pbp["season_type"] == "POST"].dropna(subset=["qtr", "total_home_score", "total_away_score"])
    d = d.sort_values(["game_id", "play_id"])
    if only_super_bowl:   # the Super Bowl is the last postseason game of each season
        last = d.groupby("season")["week"].transform("max")
        d = d[d["week"] == last]
    rows = []
    for gid, g in d.groupby("game_id"):
        diff = (g["total_home_score"] - g["total_away_score"]).abs()
        m = [float(diff[g["qtr"] <= q].iloc[-1]) if (g["qtr"] <= q).any() else 0.0 for q in (1, 2, 3, 4)]
        rows.append(dict(game_id=gid, season=int(g["season"].iloc[0]),
                         m1=m[0], m2=m[1], m3=m[2], m4=m[3], overtime=bool(g["qtr"].max() >= 5)))
    return pd.DataFrame(rows)


def calibrate_from_nflverse(seasons=range(1999, 2026), event="superbowl"):
    qm = quarter_margins(load_nflverse_pbp(list(seasons)))
    cal = load_calibration()
    cal.setdefault(event, {}).update(
        margins_empirical=qm[["m1", "m2", "m3", "m4"]].values.tolist(),
        p_overtime=float(qm["overtime"].mean()),
        margins_source=f"nflverse postseason {min(seasons)}-{max(seasons)}, {len(qm)} games")
    save_calibration(cal)
    return qm


# ---------------- TidyTuesday Super Bowl ads ----------------
def conflict_share(ads):
    """Per Super Bowl year: share of ads whose category had >= 2 competing companies advertising."""
    ads = ads.assign(category=ads["brand"].map(BRAND_CATEGORY).fillna("other"),
                     parent=ads["brand"].map(BRAND_PARENT).fillna(ads["brand"]))
    out = []
    for year, g in ads.groupby("year"):
        brands_per_cat = g.groupby("category")["parent"].nunique()
        contested = brands_per_cat[brands_per_cat >= 2].index
        out.append(dict(year=int(year), ads=len(g), share_contested=float(g["category"].isin(contested).mean())))
    return pd.DataFrame(out)


def beta_moments(x, eps=1e-3):
    x = np.clip(np.asarray(x, float), eps, 1 - eps)
    m, v = x.mean(), max(x.var(), 1e-4)
    k = max(m * (1 - m) / v - 1, 0.5)
    return float(m * k), float((1 - m) * k)


def calibrate_from_tidytuesday(url_or_path=TIDY_ADS_URL, event="superbowl"):
    ads = pd.read_csv(url_or_path)
    cs = conflict_share(ads)
    cal = load_calibration()
    cal.setdefault(event, {}).update(conflict_beta=list(beta_moments(cs["share_contested"])),
                                     conflict_source=f"TidyTuesday Super Bowl ads, {len(cs)} games")
    save_calibration(cal)
    return cs


# ---------------- Optional: price spread ----------------
def price_spread(per_advertiser_price, event="superbowl", base=None):
    """Map the relative spread of advertiser prices (10th-90th pct of advertiser medians) onto the event."""
    from sbse_core import EVENTS
    r = np.asarray(per_advertiser_price, float)
    r = r[r > 0] / np.median(r[r > 0])
    lo, hi = np.percentile(r, [10, 90]) if len(r) >= 10 else (r.min(), r.max())
    mid = np.mean(base or EVENTS[event]["price30"])
    cal = load_calibration()
    cal.setdefault(event, {}).update(price30=[float(mid * lo), float(mid * hi)])
    save_calibration(cal)
    return lo, hi


def calibrate_prices_from_ipinyou(imp_file, event="superbowl"):
    """iPinYou impression log (tab-separated, no header). Paying price = column 21 and advertiser = column 23
    (1-based, seasons 2-3). Check the column order against the README that ships with your copy."""
    imp = pd.read_csv(imp_file, sep="\t", header=None, usecols=[20, 22], names=["pay", "adv"])
    return price_spread(imp.groupby("adv")["pay"].median().values, event)


def calibrate_prices_from_criteo(attr_file, event="superbowl"):
    """criteo/criteo-attribution-dataset (Hugging Face): 'cost' per display, 'campaign' id; costs are transformed,
    so only the relative spread across campaigns is used."""
    df = pd.read_csv(attr_file, sep="\t", usecols=["campaign", "cost"])
    return price_spread(df.groupby("campaign")["cost"].median().values, event)


# ---------------- Kaggle: Super Bowl I-LIX results ----------------
def super_bowl_final_margins(df):
    """Final margins from a Super Bowl results table. Handles the usual layouts:
    separate winner/loser point columns (e.g. 'Winner Pts', 'Loser Pts') or one score column like '35-10'."""
    cols = {c.lower().replace("_", " "): c for c in df.columns}
    num = lambda c: pd.to_numeric(df[c], errors="coerce")
    w = next((cols[c] for c in cols if "win" in c and any(k in c for k in ("pts", "point", "score"))), None)
    l = next((cols[c] for c in cols if "los" in c and any(k in c for k in ("pts", "point", "score"))), None)
    if w and l and num(w).notna().mean() > 0.8:
        return (num(w) - num(l)).abs().dropna().values
    for c in df.columns:                       # fallback: a 'score' column like "35-10" or "35–10"
        s = df[c].astype(str).str.extract(r"(\d+)\s*[-–]\s*(\d+)").astype(float)
        if s.notna().all(axis=1).mean() > 0.8:
            return (s[0] - s[1]).abs().dropna().values
    raise ValueError(f"could not find score columns in {list(df.columns)}")


MARGIN_BINS = [0, 4, 8, 14, 21, 100]      # one score, one TD, two scores, three scores, blowout


def calibrate_to_super_bowls(path, event="superbowl"):
    """Reweight the nflverse postseason games so their final-margin mix matches all Super Bowls (I-LIX).
    nflverse gives quarter-by-quarter shape; this table gives the Super Bowl-specific outcome mix."""
    sb = super_bowl_final_margins(pd.read_csv(path))
    cal = load_calibration()
    ev = cal.setdefault(event, {})
    if "margins_empirical" not in ev:
        raise RuntimeError("run calibrate_from_nflverse first: the weights apply to its games")
    m4 = np.array(ev["margins_empirical"])[:, 3]
    p_sb = np.histogram(sb, MARGIN_BINS)[0] / len(sb)
    p_nfl = np.histogram(m4, MARGIN_BINS)[0] / len(m4)
    bins = np.clip(np.digitize(m4, MARGIN_BINS) - 1, 0, len(p_sb) - 1)
    wts = np.where(p_nfl[bins] > 0, p_sb[bins] / np.maximum(p_nfl[bins], 1e-9), 0)
    ev.update(margins_weights=(wts / wts.sum()).tolist(),
              margins_source=ev.get("margins_source", "") + f", reweighted to {len(sb)} Super Bowls")
    save_calibration(cal)
    return sb
