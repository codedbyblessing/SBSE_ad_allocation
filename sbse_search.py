import numpy as np
from scipy.stats import chi2
from pymoo.core.problem import ElementwiseProblem
from pymoo.core.mutation import Mutation
from pymoo.core.repair import Repair
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.optimize import minimize
from sbse_core import *
import allocators

# ---------- Realism: Mahalanobis distance from realistic game + booking profiles ----------
def realistic_profiles(n=4000, seed=11):
    """Prior over 'normal' games and booking books for the current EVENT profile."""
    rng = np.random.default_rng(seed)
    out = np.zeros((n, D))
    if "margins_empirical" in EVENT:      # real end-of-quarter margins (e.g. nflverse playoffs)
        emp = np.array(EVENT["margins_empirical"], float)
        p = EVENT.get("margins_weights")      # optional reweighting to the Super Bowl outcome mix
        out[:, 0:4] = emp[rng.choice(len(emp), size=n, p=p)] + rng.normal(0, 0.5, (n, 4))   # light jitter
    else:                                 # synthetic random walk calibrated to the mean final margin
        diff = np.cumsum(rng.normal(0, EVENT["margin_sd"], (n, 4)), axis=1)
        out[:, 0:4] = np.abs(diff)
    ot = rng.random(n) < EVENT["p_overtime"]
    out[:, 4] = np.where(ot, rng.uniform(0.5, 1, n), rng.uniform(0, 0.5, n))
    out[:, 5] = rng.uniform(0.01, 0.06, n)
    out[:, 6] = rng.random(n)
    out[:, 7] = np.minimum(rng.poisson(0.3, n), 4)
    out[:, 8] = rng.random(n)
    out[:, 9] = np.minimum(rng.poisson(0.6, n), 4)
    out[:, 10] = rng.beta(2, 8, n) * 0.5
    out[:, 11] = rng.beta(*EVENT.get("conflict_beta", (2, 6)), n)
    out[:, 12] = np.clip(0.008 * np.maximum(0, out[:, 3] - 10) + rng.normal(0, 0.02, n), 0, 0.5)
    return np.clip(out, XL, XU)

BELIEVABLE = float(np.sqrt(chi2.ppf(0.95, D)))   # Mahalanobis radius holding 95% of realistic games
_PRIOR = {}

def prior():
    """(reference sample, mean, inverse covariance) for the current event, cached."""
    if EVENT["name"] not in _PRIOR:
        ref = realistic_profiles()
        _PRIOR[EVENT["name"]] = (ref, ref.mean(0), np.linalg.inv(np.cov(ref.T) + 1e-6 * np.eye(D)))
    return _PRIOR[EVENT["name"]]

def unrealism(x):
    _, mu, cov_inv = prior()
    d = repair(x) - mu
    return float(np.sqrt(d @ cov_inv @ d))

# ---------- Fitness ----------
SUBJECTS = {"greedy": "greedy_allocate", "cpsat": "cpsat_allocate"}

def evaluate(x, alloc_fn, opt=None):
    sc = decode(x)
    rep = assess(sc, alloc_fn(sc))
    opt_net, opt_mg = opt if opt is not None else exact_optimum(sc)
    sc2 = decode(x, extra_slot=True)
    rep2 = assess(sc2, alloc_fn(sc2))
    contract = sum(a.price * a.n_spots for a in sc.advertisers if a.guaranteed) or 1.0
    excess_mg = max(0.0, rep["makegood"] - opt_mg) / contract
    mr = max(0.0, rep["net"] - rep2["net"]) / max(abs(rep["net"]), 1.0)
    hard = rep["excl"] + rep["avail"] + rep["overbook"] + rep["overrun"] / 30
    f1 = hard + 20 * excess_mg + 10 * mr                    # how badly it fails (maximize)
    f2 = max(0.0, (opt_net - rep["net"]) / max(abs(opt_net), 1.0))  # revenue gap (maximize)
    f3 = unrealism(x)                                        # unrealism (minimize)
    kinds = tuple(k for k, v in [("exclusivity", rep["excl"]), ("availability", rep["avail"]),
                                 ("overbook", rep["overbook"]), ("pod_time", rep["overrun"]),
                                 ("makegood", excess_mg > 0.01), ("metamorphic", mr > 1e-3),
                                 ("revenue_gap", f2 > 0.05)] if v)
    return np.array([f1, f2, f3]), kinds

W_SCALE = np.array([5.0, 0.3, 5.0])     # weighted-sum GA normalisation

class AdTestProblem(ElementwiseProblem):
    def __init__(self, subject, weighted=False):
        self.alloc_fn = getattr(allocators, SUBJECTS[subject])
        self.weighted = weighted
        self.archive = []                                  # every evaluation, in order
        super().__init__(n_var=D, n_obj=1 if weighted else 3, xl=XL, xu=XU)

    def _evaluate(self, x, out, *args, **kwargs):
        x = repair(x)
        f, kinds = evaluate(x, self.alloc_fn)
        self.archive.append((x, f, kinds))
        mf = np.array([-f[0], -f[1], f[2]])               # pymoo minimises
        out["F"] = (mf / W_SCALE).sum() if self.weighted else mf

class ClipRepair(Repair):
    def _do(self, problem, X, **kwargs):
        return np.array([repair(x) for x in X])

G = {n: i for i, n in enumerate(GENE_NAMES)}

class DomainMutation(Mutation):
    """Polynomial mutation + three domain moves."""
    def __init__(self, p_domain=0.3):
        super().__init__()
        self.pm = PM(eta=20)
        self.p_domain = p_domain

    def _do(self, problem, X, **kwargs):
        X = self.pm._do(problem, X, **kwargs)
        rs = kwargs.get("random_state")
        rng = rs if isinstance(rs, np.random.Generator) else np.random.default_rng(np.random.randint(2**31))
        for x in X:
            if rng.random() >= self.p_domain:
                continue
            move = rng.integers(3)
            if move == 0:      # move a cancellation to a different quarter
                x[G["n_cancel"]] = max(1, x[G["n_cancel"]])
                x[G["cancel_timing"]] = (x[G["cancel_timing"]] + rng.choice([0.25, 0.5, 0.75])) % 1.0
            elif move == 1:    # swap one advertiser's category (into / out of the contested one)
                x[G["conflict"]] += rng.choice([-1, 1]) / 30
            else:              # add a late-game audience drop
                x[G["late_drop"]] += rng.uniform(0.05, 0.2)
        return np.array([repair(x) for x in X])

# ---------- One run ----------
def run_one(subject, algo, seed, budget, pop=40, event="superbowl"):
    set_event(event)
    np.random.seed(seed)
    prob = AdTestProblem(subject, weighted=(algo == "GA"))
    if algo == "Random":
        rng = np.random.default_rng(seed)
        for _ in range(budget):
            prob._evaluate(XL + rng.random(D) * (XU - XL), {})
    else:
        kw = dict(pop_size=pop, crossover=SBX(eta=15, prob=0.9), mutation=DomainMutation(),
                  repair=ClipRepair(), eliminate_duplicates=True)
        alg = GA(**kw) if algo == "GA" else NSGA2(**kw)
        minimize(prob, alg, ("n_eval", budget), seed=seed, verbose=False)
    arch = prob.archive[:budget]
    X = np.array([a[0] for a in arch]); F = np.array([a[1] for a in arch])
    return dict(event=event, subject=subject, algo=algo, seed=seed, X=X, F=F, kinds=[a[2] for a in arch])
