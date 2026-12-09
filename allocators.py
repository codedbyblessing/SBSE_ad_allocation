"""Subjects under test: two ad allocators for a live-event broadcast.

Both receive a decoded Scenario and return a plan: a list of (advertiser_id, pod_index).
Each contains realistic, deliberately planted faults (documented below) so the
search has something real to find. Mutation testing later mutates THIS file.
"""
from ortools.sat.python import cp_model


def greedy_allocate(sc):
    """Greedy / pacing allocator.

    Planted faults:
      * the late-booking path (added later) skips the category-exclusivity
        check for 60-second spots;
      * guarantee pacing uses the previous pod's audience (one-pod lag), so it
        can stop booking a guaranteed advertiser too early when audience drops.
    """
    n_pods = len(sc.capacity)
    used = [0] * n_pods
    pod_cats = [[] for _ in range(n_pods)]
    plan = []
    order = sorted(sc.advertisers, key=lambda a: (not a.guaranteed, -a.price / a.length))
    pods_by_aud = sorted(range(n_pods), key=lambda p: -sc.audience[p])
    for a in order:
        count = 0
        delivered = 0.0
        for p in pods_by_aud:
            if count >= a.n_spots:
                break
            if a.guaranteed and delivered >= a.guarantee:
                break
            if p < a.first_pod or p > a.last_pod:
                continue
            if used[p] + a.length > sc.capacity[p]:
                continue
            if a.category in pod_cats[p] and not (a.first_pod > 0 and a.length > 30):
                continue
            used[p] += a.length
            pod_cats[p].append(a.category)
            plan.append((a.id, p))
            count += 1
            delivered += sc.audience[max(p - 1, 0)]
    return plan


def cpsat_allocate(sc):
    """In-house CP-SAT allocator.

    Planted faults:
      * audiences are rounded to the nearest 10M before modelling guarantees,
        so guarantees can be 'met' on paper but not in reality;
      * if all guarantees cannot be met together, it silently drops ALL
        guarantee constraints and re-solves.
    """
    def solve(with_guarantees):
        m = cp_model.CpModel()
        x = {}
        for a in sc.advertisers:
            for p in range(len(sc.capacity)):
                if a.first_pod <= p <= a.last_pod:
                    x[a.id, p] = m.NewBoolVar(f"x_{a.id}_{p}")
        for p in range(len(sc.capacity)):
            m.Add(sum(a.length * x[a.id, p] for a in sc.advertisers if (a.id, p) in x) <= sc.capacity[p])
            for c in set(a.category for a in sc.advertisers):
                m.Add(sum(x[a.id, p] for a in sc.advertisers if a.category == c and (a.id, p) in x) <= 1)
        for a in sc.advertisers:
            ps = [x[a.id, p] for p in range(len(sc.capacity)) if (a.id, p) in x]
            m.Add(sum(ps) <= a.n_spots)
            if with_guarantees and a.guaranteed:
                aud10 = [int(round(sc.audience[p] / 10.0)) * 10 for p in range(len(sc.capacity))]
                m.Add(sum(aud10[p] * x[a.id, p] for p in range(len(sc.capacity)) if (a.id, p) in x)
                      >= int(a.guarantee))
        m.Maximize(sum(int(a.price * 1000) * v for (aid, p), v in x.items()
                       for a in [sc.adv_by_id[aid]]))
        s = cp_model.CpSolver()
        s.parameters.num_workers = 1
        s.parameters.random_seed = 0
        s.parameters.max_deterministic_time = 0.5
        st = s.Solve(m)
        if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return None
        return [k for k, v in x.items() if s.Value(v)]

    plan = solve(True)
    if plan is None:
        plan = solve(False)
    return plan or []
