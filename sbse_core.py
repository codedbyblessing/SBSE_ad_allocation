import numpy as np
from dataclasses import dataclass, field
from scipy.optimize import milp, LinearConstraint, Bounds

# ---------- Scenario encoding ----------
GENES = [
    ("margin_q1", 0, 30), ("margin_q2", 0, 30), ("margin_q3", 0, 35), ("margin_q4", 0, 40),
    ("overtime", 0, 1), ("aud_noise", 0, 0.15), ("noise_seed", 0, 1),
    ("n_cancel", 0, 4), ("cancel_timing", 0, 1), ("n_late", 0, 4),
    ("frac_60s", 0, 0.5), ("conflict", 0, 1), ("late_drop", 0, 0.5),
]
GENE_NAMES = [g[0] for g in GENES]
XL = np.array([g[1] for g in GENES], float)
XU = np.array([g[2] for g in GENES], float)
INT_GENES = [GENE_NAMES.index("n_cancel"), GENE_NAMES.index("n_late")]
D = len(GENES)

PODS_PER_Q = 3
POD_CAP = 120          # seconds per pod
N_BASE_ADV = 18        # advertisers booked before the game
CATEGORIES = ["auto", "beer", "soda", "tech", "insurance", "streaming", "snacks", "telecom"]

# Event profiles. Super Bowl numbers are calibrated to public figures (see notebook);
# the NBA Finals profile is a rougher assumption to show the model generalises.
EVENTS = {
    "superbowl": dict(
        base_aud=[118, 121, 123, 125, 127, 126, 124, 125, 127, 129, 131, 133, 135, 137],  # millions, builds to the finish
        price30=(7.0, 10.0),        # $M per 30s spot (2026 avg ~$8M, top ~$10M)
        margin_sd=8.5,              # per-quarter score swing -> mean final margin ~13-14 pts
        p_overtime=2 / 60,          # 2 of 60 Super Bowls went to OT (LI, LVIII)
        blowout_at=10, bleed_per_pt=0.008),
    "nba_finals": dict(
        base_aud=[13, 13.5, 14, 14.5, 15, 14.5, 14.5, 15, 15.5, 16, 16.5, 17, 17.5, 18],
        price30=(0.5, 0.9),
        margin_sd=7.0,
        p_overtime=0.06,
        blowout_at=12, bleed_per_pt=0.006),
}
EVENT = dict(name="superbowl", **EVENTS["superbowl"])

CALIBRATION_FILE = "calibration.json"   # optional: written by the data-calibration cells

def set_event(name):
    """Select an event profile, applying any data-driven calibration found on disk."""
    import json, os
    EVENT.clear(); EVENT.update(name=name, **EVENTS[name])
    if os.path.exists(CALIBRATION_FILE):
        EVENT.update(json.load(open(CALIBRATION_FILE)).get(name, {}))


@dataclass
class Advertiser:
    id: int
    category: str
    length: int        # seconds
    price: float       # $M per spot
    n_spots: int
    guaranteed: bool
    guarantee: float   # millions of impressions
    first_pod: int = 0
    last_pod: int = 99


@dataclass
class Scenario:
    capacity: list
    audience: list
    advertisers: list
    quarter_of_pod: list
    x: np.ndarray = None
    adv_by_id: dict = field(default_factory=dict)


def make_portfolio(seed=7, n=30):
    """Synthetic advertiser portfolio, fixed seed (30 advertisers)."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        n_spots = int(rng.integers(1, 4))
        guaranteed = bool(rng.random() < 0.45)
        out.append(dict(id=i, category=CATEGORIES[int(rng.integers(len(CATEGORIES)))],
                        price_u=float(rng.random()), n_spots=n_spots,
                        guaranteed=guaranteed, rank=float(rng.random())))
    return out

PORTFOLIO = make_portfolio()


def repair(x):
    """Keep every scenario valid: clip to bounds, round integer genes."""
    x = np.clip(np.asarray(x, float), XL, XU)
    x[INT_GENES] = np.round(x[INT_GENES])
    return x


def decode(x, extra_slot=False):
    x = repair(x)
    g = dict(zip(GENE_NAMES, x))
    ot = g["overtime"] > 0.5
    n_q = 5 if ot else 4
    quarter_of_pod = [q for q in range(n_q) for _ in range(PODS_PER_Q if q < 4 else 2)]
    n_pods = len(quarter_of_pod)
    margins = [g["margin_q1"], g["margin_q2"], g["margin_q3"], g["margin_q4"], 0.0]
    aud = np.array(EVENT["base_aud"], float)[:n_pods].copy()
    for p, q in enumerate(quarter_of_pod):
        m = margins[min(q, 3)] if q < 4 else 0.0
        if q >= 2:                       # blowouts bleed viewers in the second half
            aud[p] *= 1 - EVENT["bleed_per_pt"] * max(0.0, m - EVENT["blowout_at"])
        if q == 3 and m < 4:             # close finish pulls viewers in
            aud[p] *= 1.05
        if q >= 3:
            aud[p] *= 1 - g["late_drop"]
    rng = np.random.default_rng(int(g["noise_seed"] * 1e6))
    aud *= 1 + rng.normal(0, g["aud_noise"], n_pods)
    aud = np.maximum(aud, 10.0)

    cap = [POD_CAP if q < 4 else 90 for q in quarter_of_pod]
    if extra_slot:                       # metamorphic follow-up: one more 30s slot
        cap[int(np.argmax(aud))] += 30

    base = PORTFOLIO[:N_BASE_ADV]
    late = PORTFOLIO[N_BASE_ADV:N_BASE_ADV + int(g["n_late"])]
    # conflict: the lowest-ranked fraction of advertisers move into "auto"
    conflict_cut = np.quantile([a["rank"] for a in PORTFOLIO], g["conflict"]) if g["conflict"] > 0 else -1
    long_cut = np.quantile([a["rank"] for a in PORTFOLIO], 1 - g["frac_60s"]) if g["frac_60s"] > 0 else 2
    n_cancel = int(g["n_cancel"])
    cancel_q = int(min(3, g["cancel_timing"] * 4))
    start = int(g["noise_seed"] * 1000) % N_BASE_ADV
    cancelled = {(start + 5 * k) % N_BASE_ADV for k in range(n_cancel)}

    advs = []
    expected_pod_aud = float(np.mean(EVENT["base_aud"][:12]))
    lo, hi = EVENT["price30"]
    for a, is_late in [(a, False) for a in base] + [(a, True) for a in late]:
        length = 60 if a["rank"] >= long_cut else 30
        cat = "auto" if a["rank"] <= conflict_cut else a["category"]
        price = (lo + a["price_u"] * (hi - lo)) * length / 30 * (1.3 if is_late else 1.0)
        first = PODS_PER_Q * 2 if is_late else 0
        last = n_pods - 1
        if a["id"] in cancelled:
            last = cancel_q * PODS_PER_Q - 1
            if last < 0:
                continue
        guar = 0.9 * a["n_spots"] * expected_pod_aud if a["guaranteed"] else 0.0
        advs.append(Advertiser(a["id"], cat, length, price, a["n_spots"], a["guaranteed"], guar, first, last))
    sc = Scenario(cap, list(aud), advs, quarter_of_pod, x)
    sc.adv_by_id = {a.id: a for a in advs}
    return sc


# ---------- Oracles ----------
def assess(sc, plan):
    """Constraint checker + make-good liability. Returns a dict report."""
    n_pods = len(sc.capacity)
    used = [0] * n_pods
    cats = [[] for _ in range(n_pods)]
    delivered = {a.id: 0.0 for a in sc.advertisers}
    spots = {a.id: 0 for a in sc.advertisers}
    avail_viol = 0
    seen = set()
    dup = 0
    for aid, p in plan:
        a = sc.adv_by_id[aid]
        if (aid, p) in seen:
            dup += 1
        seen.add((aid, p))
        used[p] += a.length
        cats[p].append(a.category)
        delivered[aid] += sc.audience[p]
        spots[aid] += 1
        if not (a.first_pod <= p <= a.last_pod):
            avail_viol += 1
    excl = sum(len(c) - len(set(c)) for c in cats)
    overrun = sum(max(0, u - c) for u, c in zip(used, sc.capacity))
    over_booked = sum(max(0, spots[a.id] - a.n_spots) for a in sc.advertisers)
    shortfall = 0.0
    makegood = 0.0
    for a in sc.advertisers:
        if a.guaranteed:                 # pre-sold: under-delivery (incl. not airing) is owed back
            frac = max(0.0, a.guarantee - delivered[a.id]) / a.guarantee
            shortfall += frac
            makegood += frac * a.price * a.n_spots
    gross = sum(sc.adv_by_id[aid].price for aid, p in plan)
    return dict(excl=excl, overrun=overrun, avail=avail_viol, overbook=over_booked + dup,
                shortfall=shortfall, makegood=makegood, gross=gross, net=gross - makegood,
                first_q=min((sc.quarter_of_pod[p] for _, p in plan), default=-1))


def exact_optimum(sc):
    """Exact MIP (HiGHS via scipy): max revenue - make-good, same rules as the oracle."""
    from scipy.sparse import coo_matrix
    advs, n_pods = sc.advertisers, len(sc.capacity)
    keys = [(a, p) for a in advs for p in range(n_pods) if a.first_pod <= p <= a.last_pod]
    gadv = [a for a in advs if a.guaranteed]
    gpos = {a.id: k for k, a in enumerate(gadv)}
    nx, ns = len(keys), len(gadv)
    cats = sorted(set(a.category for a in advs))
    aidx = {a.id: i for i, a in enumerate(advs)}
    # row blocks: capacity (n_pods) | exclusivity (n_pods*len(cats)) | spot limits (len(advs)) | shortfall (ns)
    r_excl0, r_lim0 = n_pods, n_pods + n_pods * len(cats)
    r_sf0 = r_lim0 + len(advs)
    R, C, V = [], [], []
    for j, (a, p) in enumerate(keys):
        R += [p, r_excl0 + p * len(cats) + cats.index(a.category), r_lim0 + aidx[a.id]]
        C += [j, j, j]
        V += [a.length, 1, 1]
        if a.guaranteed:
            R.append(r_sf0 + gpos[a.id]); C.append(j); V.append(sc.audience[p])
    for k in range(ns):
        R.append(r_sf0 + k); C.append(nx + k); V.append(1.0)
    n_rows = r_sf0 + ns
    A = coo_matrix((V, (R, C)), shape=(n_rows, nx + ns)).tocsr()
    lb = np.r_[np.full(r_sf0, -np.inf), [a.guarantee for a in gadv]]
    ub = np.r_[sc.capacity, np.ones(n_pods * len(cats)), [a.n_spots for a in advs], np.full(ns, np.inf)]
    c = np.r_[[-a.price for a, p in keys], [a.price * a.n_spots / a.guarantee for a in gadv]]
    bounds = Bounds(np.zeros(nx + ns), np.r_[np.ones(nx), [a.guarantee for a in gadv]])
    res = milp(c, constraints=LinearConstraint(A, lb, ub),
               integrality=np.r_[np.ones(nx), np.zeros(ns)], bounds=bounds, options=dict(time_limit=3, mip_rel_gap=1e-3))
    if not res.success:
        return np.nan, np.nan
    return -res.fun, float(res.x[nx:] @ c[nx:])   # (optimal net revenue, its make-good)
