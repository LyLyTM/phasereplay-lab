"""Exact toy model of phase-keyed replay retrieval.

Inspired by the abstract of *Alignment-Keyed Replay* (arXiv:2612.36454).
This module does not reproduce the authors' encoder, data or experiments.
Every model below is defined explicitly so that retrieval outcomes can be
counted exactly with ``Fraction`` arithmetic: candidate pools are finite
multisets of typed samples, ranking scores are rational, ties are broken
uniformly at random (multivariate hypergeometric), key noise is binomial,
and adaptation success is a stated function of the retrieved multiset.
"""

from fractions import Fraction
from itertools import product
from math import comb

F = Fraction


# --------------------------------------------------------------------------
# Exact distributions
# --------------------------------------------------------------------------

def binom_pmf(n, p):
    """Exact PMF of Binomial(n, p) as {count: probability}."""
    p = F(p)
    return {i: F(comb(n, i)) * p ** i * (1 - p) ** (n - i) for i in range(n + 1)}


def hypergeom_pmf(population, successes, draws):
    """Exact PMF of successes drawn without replacement."""
    out = {}
    denom = comb(population, draws)
    lo = max(0, draws - (population - successes))
    hi = min(successes, draws)
    for i in range(lo, hi + 1):
        out[i] = F(comb(successes, i) * comb(population - successes, draws - i), denom)
    return out


# --------------------------------------------------------------------------
# Typed candidate pools and ranking
# --------------------------------------------------------------------------
# A candidate type is a tuple (label, count, visual, phase_match, utility):
#   visual      -- cosine-like appearance similarity to the query (Fraction)
#   phase_match -- 1 if the sample's execution phase is compatible, else 0
#   utility     -- signed training value if replayed (Fraction)

def make_type(label, count, visual, phase_match, utility):
    return (label, int(count), F(visual), int(phase_match), F(utility))


def _score_groups(types, score_fn):
    """Group types by score, descending. Returns [(score, [type, ...])]."""
    groups = {}
    for t in types:
        if t[1] > 0:
            groups.setdefault(score_fn(t), []).append(t)
    return sorted(groups.items(), key=lambda kv: kv[0], reverse=True)


def _allocations(counts, draws):
    """All allocations of `draws` over bins capped by `counts`, with weights.

    Yields (allocation tuple, multivariate-hypergeometric probability).
    """
    total = sum(counts)
    denom = comb(total, draws)
    ranges = [range(max(0, draws - (total - c)), min(c, draws) + 1) for c in counts]
    for alloc in product(*ranges):
        if sum(alloc) != draws:
            continue
        num = 1
        for c, a in zip(counts, alloc):
            num *= comb(c, a)
        yield alloc, F(num, denom)


def topk_distribution(types, k, score_fn):
    """Exact distribution of the retrieved multiset.

    Returns {counts_tuple_aligned_with_types: probability}.  Whole score
    groups above the cut are taken deterministically; the group straddling
    the cut is sampled without replacement (uniform tie-breaking).
    """
    index = {t[0]: i for i, t in enumerate(types)}
    base = [0] * len(types)
    remaining = k
    dist = {tuple(base): F(1)}
    for _score, group in _score_groups(types, score_fn):
        if remaining == 0:
            break
        group_total = sum(t[1] for t in group)
        if group_total <= remaining:
            new = {}
            for counts, prob in dist.items():
                c = list(counts)
                for t in group:
                    c[index[t[0]]] += t[1]
                new[tuple(c)] = new.get(tuple(c), F(0)) + prob
            dist = new
            remaining -= group_total
        else:
            new = {}
            for counts, prob in dist.items():
                for alloc, w in _allocations([t[1] for t in group], remaining):
                    c = list(counts)
                    for t, a in zip(group, alloc):
                        c[index[t[0]]] += a
                    new[tuple(c)] = new.get(tuple(c), F(0)) + prob * w
            dist = new
            remaining = 0
    return dist


def expected_counts(types, k, score_fn):
    """Expected retrieved count per type (exact, no distribution needed)."""
    out = {t[0]: F(0) for t in types}
    remaining = k
    for _score, group in _score_groups(types, score_fn):
        if remaining == 0:
            break
        group_total = sum(t[1] for t in group)
        take = min(remaining, group_total)
        for t in group:
            out[t[0]] += F(take * t[1], group_total)
        remaining -= take
    return out


def summarise(types, k, score_fn):
    """Expected compatible fraction, relevant fraction and total utility."""
    exp = expected_counts(types, k, score_fn)
    compat = sum(exp[t[0]] for t in types if t[3] == 1)
    utility = sum(exp[t[0]] * t[4] for t in types)
    return {
        "counts": exp,
        "compat_frac": compat / k,
        "utility": utility,
        "utility_per_sample": utility / k,
    }


def majority_success(types, k, score_fn, harm=F(1)):
    """P(compatible votes outweigh incompatible votes weighted by harm).

    Each compatible sample votes +1, each incompatible sample votes -harm;
    success is a strictly positive total (ties fail).  Exact over the
    tie-breaking distribution.
    """
    dist = topk_distribution(types, k, score_fn)
    total = F(0)
    for counts, prob in dist.items():
        vote = sum(c if t[3] == 1 else -harm * c for c, t in zip(counts, types))
        if vote > 0:
            total += prob
    return total


# Score functions -----------------------------------------------------------

def cosine_score(t):
    return t[2]


def weighted_score(lam):
    lam = F(lam)
    return lambda t: t[2] + lam * t[3]


def phase_only_score(t):
    return F(t[3])


# --------------------------------------------------------------------------
# Standard pool: one query phase, one alias phase, irrelevant remainder
# --------------------------------------------------------------------------

def standard_pool(compat_relevant=3, alias=10, compat_irrelevant=30,
                  incompat_irrelevant=30, visual_cr=F(3, 4), visual_alias=F(1),
                  visual_ci=F(1, 2), visual_ii=F(1, 4),
                  util_cr=F(1), util_alias=F(-1), util_ci=F(-3, 2), util_ii=F(0)):
    """Pool for a query whose appearance was shifted in the target domain.

    Compatible+relevant samples (same phase, same object) look slightly
    *less* similar than alias samples (incompatible phase, same object,
    e.g. retreating vs approaching) because of the appearance shift.
    Compatible+irrelevant samples (same phase, wrong object) actively teach
    the wrong target; incompatible+irrelevant samples are inert filler.
    """
    return [
        make_type("CR", compat_relevant, visual_cr, 1, util_cr),
        make_type("ALIAS", alias, visual_alias, 0, util_alias),
        make_type("CI", compat_irrelevant, visual_ci, 1, util_ci),
        make_type("II", incompat_irrelevant, visual_ii, 0, util_ii),
    ]


def alias_pool(compat=20, alias=10, other=60):
    """Cosine pool where compatible and alias samples tie on appearance."""
    return [
        make_type("CR", compat, 1, 1, 1),
        make_type("ALIAS", alias, 1, 0, -1),
        make_type("OTHER", other, 0, 0, 0),
    ]


# --------------------------------------------------------------------------
# Noisy temporal key
# --------------------------------------------------------------------------

def noisy_key_summary(types, k, lam, q_compat, q_incompat):
    """Expected retrieval summary when the phase key is noisy.

    Each compatible sample's key matches the query phase with probability
    ``q_compat``; each incompatible sample's key falsely matches with
    probability ``q_incompat`` (confusion into the query phase).  Score is
    visual + lam * key_match.  Exact by enumerating binomial key-match
    counts per type and averaging the (exact) expected retrieved counts.
    """
    lam = F(lam)
    per_type = []
    for t in types:
        q = q_compat if t[3] == 1 else q_incompat
        per_type.append(binom_pmf(t[1], q))
    agg_counts = {t[0]: F(0) for t in types}
    for combo in product(*[sorted(d.items()) for d in per_type]):
        prob = F(1)
        scored = []
        for t, (matched, p) in zip(types, combo):
            prob *= p
            if prob == 0:
                break
            if matched:
                scored.append(make_type(t[0] + "+", matched, t[2] + lam, t[3], t[4]))
            if t[1] - matched:
                scored.append(make_type(t[0] + "-", t[1] - matched, t[2], t[3], t[4]))
        if prob == 0:
            continue
        exp = expected_counts(scored, k, cosine_score)
        for label, v in exp.items():
            agg_counts[label.rstrip("+-")] += prob * v
    compat = sum(agg_counts[t[0]] for t in types if t[3] == 1)
    utility = sum(agg_counts[t[0]] * t[4] for t in types)
    return {"counts": agg_counts, "compat_frac": compat / k, "utility": utility}


# --------------------------------------------------------------------------
# Elapsed-time key, pooled history, order-aware window
# --------------------------------------------------------------------------

def elapsed_key_census(durations=(8, 12, 16), phases=4, query_progress=F(1, 8),
                       nominal_duration=12, tolerance=F(1, 16)):
    """Census of elapsed-time keys under speed warp.

    A trajectory of duration D is split into ``phases`` equal progress
    bands.  The query sits at ``query_progress`` of a nominal trajectory;
    its elapsed-time key is query_progress * nominal_duration.  A stored
    frame matches the key if its absolute elapsed time is within
    ``tolerance * nominal_duration`` of the query's.  Returns, per stored
    duration, the fraction of key-matching frames that are phase-compatible
    and the fraction of compatible frames the key recovers.  Frames are the
    integer time steps 0..D-1, phase = floor(phases * t / D).
    """
    query_phase = int(query_progress * phases)
    query_time = query_progress * nominal_duration
    tol = tolerance * nominal_duration
    out = {}
    for d in durations:
        matched = compat_matched = compat_total = 0
        for t in range(d):
            phase = (phases * t) // d
            if phase == query_phase:
                compat_total += 1
            if abs(F(t) - query_time) <= tol:
                matched += 1
                if phase == query_phase:
                    compat_matched += 1
        out[d] = {
            "matched": matched,
            "compat_of_matched": F(compat_matched, matched) if matched else None,
            "recall_of_compat": F(compat_matched, compat_total) if compat_total else None,
        }
    return out

def elapsed_aggregate_census(durations, phases=4, nominal_duration=12,
                             tolerance=F(1, 8)):
    """Aggregate elapsed-key census over all query frames.

    Queries are every frame of a nominal-duration trajectory; the store
    holds every frame of trajectories with the given durations (speed
    warp).  A stored frame matches a query if absolute elapsed times are
    within ``tolerance * nominal_duration``.  Returns total matches, the
    compatible fraction among matches, and recall of compatible frames.
    With no warp (durations == (nominal,)) the key is nearly a phase key;
    warp destroys it because phase is a function of progress, not time.
    """
    tol = tolerance * nominal_duration
    matched = compat_matched = compat_total = 0
    for tq in range(nominal_duration):
        query_phase = (phases * tq) // nominal_duration
        for d in durations:
            for ts in range(d):
                phase = (phases * ts) // d
                if phase == query_phase:
                    compat_total += 1
                if abs(F(ts) - tq) <= tol:
                    matched += 1
                    if phase == query_phase:
                        compat_matched += 1
    return {
        "matched": matched,
        "compat_of_matched": F(compat_matched, matched),
        "recall_of_compat": F(compat_matched, compat_total),
    }


def pooled_history_collisions(window):
    """Binary appearance windows: pooled (order-free) vs order-aware keys.

    A pooled-history key sees only the multiset/sum of the window, so a
    window and its time-reverse always collide.  Returns the number of
    windows, pooled-key classes, and windows whose reverse is a *different*
    window with the same pooled key (direction invisible to pooling).
    """
    windows = list(product((0, 1), repeat=window))
    pooled_classes = len({sum(w) for w in windows})
    direction_invisible = sum(1 for w in windows if w[::-1] != w)
    return {
        "windows": len(windows),
        "pooled_classes": pooled_classes,
        "direction_invisible": direction_invisible,
        "direction_invisible_frac": F(direction_invisible, len(windows)),
    }


def window_direction_accuracy(window, flip):
    """P(majority of observed increments has the true sign).

    Approaching vs retreating differ only in the sign of appearance change.
    Each of the ``window - 1`` increments is observed with the wrong sign
    with probability ``flip``; ties (even increment count) count as half.
    A single frame (window=1) carries no direction information: 1/2.
    """
    n = window - 1
    if n == 0:
        return F(1, 2)
    pmf = binom_pmf(n, 1 - F(flip))  # correct-sign increments
    total = F(0)
    for correct, p in pmf.items():
        if 2 * correct > n:
            total += p
        elif 2 * correct == n:
            total += p / 2
    return total


def window_staleness(window, steps_since_transition):
    """Fraction of a causal window that predates the current phase.

    ``steps_since_transition`` frames of the current phase exist (including
    the query frame); the rest of the window is stale previous-phase data.
    """
    fresh = min(window, steps_since_transition)
    return F(window - fresh, window)


# --------------------------------------------------------------------------
# Demo count, buffer capacity, prior-domain trade-off
# --------------------------------------------------------------------------

def demo_pool(target_demos, alias=10, compat_irrelevant=30, incompat_irrelevant=30):
    """Pool where each target demo contributes one compatible+relevant frame."""
    return standard_pool(compat_relevant=target_demos, alias=alias,
                         compat_irrelevant=compat_irrelevant,
                         incompat_irrelevant=incompat_irrelevant)


def coverage_success(samples, p_each):
    """P(at least one of `samples` retained samples covers the needed case)."""
    return 1 - (1 - F(p_each)) ** samples


def buffer_frontier(capacity=20, p_target=F(1, 5), p_prior=F(1, 10)):
    """Target/prior success as target samples displace prior samples.

    A fixed replay buffer of ``capacity`` slots; ``t`` slots hold target
    samples, the rest prior-domain samples.  Success in each domain is the
    coverage probability of its retained samples.  Returns rows
    (t, target_success, prior_success).
    """
    return [(t, coverage_success(t, p_target),
             coverage_success(capacity - t, p_prior))
            for t in range(capacity + 1)]


# --------------------------------------------------------------------------
# Phase granularity
# --------------------------------------------------------------------------

def granularity_pool(phases, per_phase=10):
    """Appearance repeats every other phase (near/far alternation).

    The query phase is 0 (even).  All even phases share its appearance
    (visual=1); odd phases look different (visual=0).  Only phase 0 is
    compatible.  Cosine retrieval ties over all even phases.
    """
    types = [make_type("CR", per_phase, 1, 1, 1)]
    alias_phases = phases // 2 - 1
    if alias_phases > 0:
        types.append(make_type("ALIAS", alias_phases * per_phase, 1, 0, -1))
    odd_phases = phases - phases // 2
    types.append(make_type("OTHER", odd_phases * per_phase, 0, 0, 0))
    return types


# --------------------------------------------------------------------------
# Appearance shift with score noise
# --------------------------------------------------------------------------

def shift_summary(shift, lam, compat=10, alias=10, other=30, k=5):
    """Retrieval when target appearance shift degrades visual scores.

    Each compatible+relevant sample's visual score is 1 with probability
    1-shift and 1/2 with probability shift (shifted appearance); alias
    samples (old domain, unshifted) keep visual=1.  Score = visual +
    lam * phase_match.  Exact over the binomial count of unshifted CR.
    """
    lam = F(lam)
    agg = {"CR": F(0), "ALIAS": F(0), "OTHER": F(0)}
    for unshifted, prob in binom_pmf(compat, 1 - F(shift)).items():
        types = [
            make_type("CR", unshifted, 1 + lam, 1, 1),
            make_type("CRs", compat - unshifted, F(1, 2) + lam, 1, 1),
            make_type("ALIAS", alias, 1, 0, -1),
            make_type("OTHER", other, 0, 0, 0),
        ]
        exp = expected_counts([t for t in types if t[1] > 0], k, cosine_score)
        agg["CR"] += prob * (exp.get("CR", F(0)) + exp.get("CRs", F(0)))
        agg["ALIAS"] += prob * exp.get("ALIAS", F(0))
        agg["OTHER"] += prob * exp.get("OTHER", F(0))
    return {"counts": agg, "compat_frac": agg["CR"] / k,
            "utility": agg["CR"] - agg["ALIAS"]}


# --------------------------------------------------------------------------
# Neighbour metric vs success; duplicate neighbours
# --------------------------------------------------------------------------

def success_from_compat_frac(frac, k=5, harm=F(1)):
    """Majority-vote success when each neighbour is compatible w.p. frac."""
    pmf = binom_pmf(k, frac)
    return sum(p for c, p in pmf.items() if c > harm * (k - c))


def breakeven_frac(harm):
    """Compatible fraction at which weighted votes break even."""
    harm = F(harm)
    return harm / (1 + harm)


def duplicate_majority_success(blocks, block_size, frac, harm=F(1)):
    """Majority success when neighbours arrive as duplicate blocks.

    ``blocks`` independent blocks of ``block_size`` identical neighbours
    (same trajectory, near-duplicate frames); each block is compatible
    with probability ``frac``.  Total neighbours = blocks * block_size.
    """
    pmf = binom_pmf(blocks, frac)
    total = F(0)
    for b, p in pmf.items():
        compat = b * block_size
        incompat = (blocks - b) * block_size
        if compat > harm * incompat:
            total += p
    return total
