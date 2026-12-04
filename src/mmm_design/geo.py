"""Allocating experimental spend variation across regions when region effects
are partially pooled.

Conjugate Gaussian setting: region g has effect beta_g = mu + eta_g with
eta_g ~ N(0, tau^2); an experiment of amplitude delta_g >= 0 in region g gives
an unbiased estimate of beta_g with variance v_g / delta_g^2 (v_g folds in the
noise of the region, the length of the test and its time pattern). The
posterior precision of mu gains

    h_g(delta_g) = delta_g^2 / (tau^2 delta_g^2 + v_g)

from region g. With a budget that is linear in the amplitude (extra spend of a
heavy-up, or spend withheld in a go-dark), h_g is convex then concave and the
best design treats a few regions fully; with a cost that is quadratic in the
amplitude (revenue lost to symmetric variation), h_g is concave in the cost
and the best design spreads the budget.
"""

import numpy as np
from scipy.optimize import brentq, minimize


def precision_gain(delta, tau, v):
    """Gain in the posterior precision of mu, summed over regions."""
    delta = np.asarray(delta, dtype=float)
    d2 = delta**2
    return float(np.sum(d2 / (tau**2 * d2 + np.asarray(v, dtype=float))))


def optimal_region_count(kappa, n_regions):
    """Number of regions to treat equally when kappa = tau * budget / sqrt(v).

    k regions beat k + 1 exactly when k (k + 1) >= kappa^2, so the best count
    is the smallest k with k (k + 1) >= kappa^2, capped at the number of
    regions and at least one.
    """
    if kappa <= 0:
        return 1
    k = int(np.ceil((np.sqrt(1 + 4 * kappa**2) - 1) / 2))
    return int(min(max(k, 1), n_regions))


def equal_split_design(budget, tau, v, n_regions):
    """Amplitudes of the best equal split for identical regions, linear cost."""
    if tau == 0:
        k = 1
    else:
        k = optimal_region_count(tau * budget / np.sqrt(v), n_regions)
    delta = np.zeros(n_regions)
    delta[:k] = budget / k
    return delta


def envelope_bound(budget, tau, v, cost, upper=None):
    """Upper bound on the precision gain under sum(cost * delta) <= budget.

    Maximises the sum of the concave envelopes of h_g, a concave problem
    solved by bisection on the multiplier of the budget. Returns the bound and
    the relaxed allocation; where every relaxed amplitude is 0 or at least
    sqrt(v_g) / tau the envelope equals h_g and the allocation is optimal.
    """
    v = np.asarray(v, dtype=float)
    cost = np.asarray(cost, dtype=float)
    upper = np.full_like(v, np.inf) if upper is None else np.asarray(upper, dtype=float)
    # with an amplitude cap below the knee the envelope is the chord to the cap
    knee = np.minimum(np.sqrt(v) / tau, upper)
    slope = knee / (tau**2 * knee**2 + v) / cost  # envelope gain per unit of budget

    def allocation(lam):
        # past the knee, solve h'(delta) / cost = lam
        out = np.zeros_like(v)
        for g in range(len(v)):
            if slope[g] <= lam:
                continue

            def excess(d, g=g):
                return 2 * v[g] * d / (tau**2 * d**2 + v[g]) ** 2 / cost[g] - lam

            if excess(knee[g]) <= 0:
                out[g] = knee[g]
                continue
            if np.isfinite(upper[g]) and excess(upper[g]) >= 0:
                out[g] = upper[g]
                continue
            hi = knee[g]
            while excess(hi) > 0:
                hi *= 2
            out[g] = brentq(excess, knee[g], min(hi, upper[g]))
        return out

    lo, hi = 0.0, float(slope.max())
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if np.sum(cost * allocation(mid)) > budget:
            lo = mid
        else:
            hi = mid
    alloc = allocation(hi)
    # spend what is left on the marginal regions, inside their linear part
    left = budget - np.sum(cost * alloc)
    for g in np.argsort(-slope):
        if left <= 0:
            break
        if alloc[g] < knee[g] and slope[g] >= hi * (1 - 1e-9):
            add = min(left / cost[g], knee[g] - alloc[g])
            alloc[g] += add
            left -= add * cost[g]
    gain = np.where(
        alloc <= knee, alloc * slope * cost, alloc**2 / (tau**2 * alloc**2 + v)
    )
    return float(np.sum(gain)), alloc


def allocate_linear(budget, tau, v, cost, upper=None, starts=20, seed=0):
    """Best amplitudes found under sum(cost * delta) = budget, with the bound.

    Tries, for every k, the k most efficient regions (efficiency
    1 / (cost sqrt(v))) and a local optimiser from several starts. Returns the
    amplitudes, their precision gain and the envelope bound.
    """
    v = np.asarray(v, dtype=float)
    cost = np.asarray(cost, dtype=float)
    upper = np.full_like(v, np.inf) if upper is None else np.asarray(upper, dtype=float)
    n = len(v)
    budget = min(
        budget, float(cost @ np.where(np.isfinite(upper), upper, budget / cost))
    )
    order = np.argsort(cost * np.sqrt(v))
    rng = np.random.default_rng(seed)
    best_val, best = -np.inf, None

    def neg(d):
        return -precision_gain(d, tau, v)

    def grad(d):
        return -2 * v * d / (tau**2 * d**2 + v) ** 2

    cons = ({"type": "eq", "fun": lambda d: cost @ d - budget, "jac": lambda d: cost},)
    candidates = []
    for k in range(1, n + 1):
        d = np.zeros(n)
        d[order[:k]] = budget / k / cost[order[:k]]
        candidates.append(np.minimum(d, upper))
    # the relaxed optimum of the envelope bound is feasible, and so is filling
    # regions to their cap in order of envelope slope
    _, relaxed = envelope_bound(budget, tau, v, cost, upper)
    candidates.append(relaxed)
    knee = np.minimum(np.sqrt(v) / tau, upper)
    left, greedy = budget, np.zeros(n)
    for g in np.argsort(-knee / (tau**2 * knee**2 + v) / cost):
        greedy[g] = min(knee[g], left / cost[g])
        left -= greedy[g] * cost[g]
    if left > 1e-12 * budget:
        for g in np.argsort(-knee / (tau**2 * knee**2 + v) / cost):
            add = min(upper[g] - greedy[g], left / cost[g])
            greedy[g] += add
            left -= add * cost[g]
    candidates.append(greedy)
    for _ in range(starts):
        w = rng.dirichlet(np.ones(n)) * (rng.random(n) < 0.5)
        if w.sum() == 0:
            continue
        candidates.append(np.minimum(budget * w / w.sum() / cost, upper))
    bounds = [(0, None if not np.isfinite(u) else u) for u in upper]
    for d0 in candidates:
        res = minimize(
            neg, d0, jac=grad, bounds=bounds, constraints=cons, method="SLSQP"
        )
        d = np.clip(res.x, 0, upper)
        if abs(cost @ d - budget) > 1e-6 * budget:
            continue
        val = precision_gain(d, tau, v)
        if val > best_val:
            best_val, best = val, d
    bound, _ = envelope_bound(budget, tau, v, cost, upper)
    return best, best_val, bound


def allocate_quadratic(budget, tau, v, cost):
    """Optimal squared amplitudes under sum(cost * delta^2) <= budget.

    With u = delta^2 the gain u / (tau^2 u + v) is concave, and the optimum is
    water-filling: u_g = max(0, (sqrt(v_g / (lam cost_g)) - v_g) / tau^2).
    Returns the amplitudes delta_g = sqrt(u_g).
    """
    v = np.asarray(v, dtype=float)
    cost = np.asarray(cost, dtype=float)
    if tau == 0:
        # gain linear in u: everything on the region with the best v * cost
        u = np.zeros_like(v)
        g = int(np.argmin(v * cost))
        u[g] = budget / cost[g]
        return np.sqrt(u)

    def u_of(lam):
        return np.maximum(0.0, (np.sqrt(v / (lam * cost)) - v) / tau**2)

    lo, hi = 1e-300, float(np.max(1 / (v * cost)))
    for _ in range(400):
        mid = np.sqrt(lo * hi)
        if np.sum(cost * u_of(mid)) > budget:
            lo = mid
        else:
            hi = mid
    return np.sqrt(u_of(hi))
