"""Eight exact tables for phasereplay-lab. Run: python3 -m benchmarks.bench"""

from fractions import Fraction as F

from phasereplay.core import (
    alias_pool, breakeven_frac, buffer_frontier, cosine_score,
    coverage_success, duplicate_majority_success, elapsed_aggregate_census,
    granularity_pool, majority_success, noisy_key_summary,
    pooled_history_collisions, shift_summary, standard_pool,
    success_from_compat_frac, summarise, weighted_score,
    window_direction_accuracy, window_staleness,
)


def pct(x):
    return f"{float(x) * 100:6.2f}%"


def table1_alias():
    print("== 1. Cosine aliasing: compatible 20 tie with alias pool, k=5 ==")
    for alias in (0, 5, 10, 20, 40):
        pool = alias_pool(20, alias, 60)
        s = summarise(pool, 5, cosine_score)
        print(f"  alias={alias:2d}  incompatible={pct(1 - s['compat_frac'])}"
              f"  majority-success={pct(majority_success(pool, 5, cosine_score))}")
    pool = alias_pool(20, 10, 60)
    for k in (1, 3, 5, 9, 15):
        s = summarise(pool, k, cosine_score)
        print(f"  k={k:2d}  incompatible={pct(1 - s['compat_frac'])}"
              f"  majority-success={pct(majority_success(pool, k, cosine_score))}")


def table2_lambda():
    print("== 2. Visual+lambda*phase weight (standard pool, k=5) ==")
    pool = standard_pool()
    for lam in (F(0), F(1, 8), F(1, 4), F(3, 8), F(1, 2), F(5, 8), F(1), F(2)):
        s = summarise(pool, 5, weighted_score(lam))
        c = s["counts"]
        print(f"  lambda={str(lam):>4}  compat={pct(s['compat_frac'])}"
              f"  utility={float(s['utility']):+.3f}"
              f"  CR={float(c['CR']):.2f} ALIAS={float(c['ALIAS']):.2f}"
              f" CI={float(c['CI']):.2f}")


def table3_noisy_key():
    print("== 3. Noisy phase key: recall q vs false-match rate r (lambda=3/8) ==")
    pool = standard_pool(compat_relevant=4, alias=8,
                         compat_irrelevant=12, incompat_irrelevant=12)
    for q in (F(1, 2), F(3, 4), F(9, 10), F(1)):
        row = []
        for r in (F(0), F(1, 4), F(1, 2)):
            s = noisy_key_summary(pool, 5, F(3, 8), q, r)
            row.append(f"r={r}: compat={pct(s['compat_frac'])}"
                       f" util={float(s['utility']):+.2f}")
        print(f"  q={str(q):>4}  " + " | ".join(row))


def table4_keys():
    print("== 4. Elapsed-time key under speed warp; pooled vs order-aware ==")
    for durations in ((12,), (10, 12, 14), (8, 12, 16), (6, 12, 24), (4, 12, 36)):
        c = elapsed_aggregate_census(durations)
        print(f"  durations={durations}  compat-of-matched="
              f"{pct(c['compat_of_matched'])}  recall={pct(c['recall_of_compat'])}")
    for tol in (F(0), F(1, 12), F(1, 6), F(1, 4)):
        c = elapsed_aggregate_census((8, 12, 16), tolerance=tol)
        print(f"  tol={str(tol):>4} (8,12,16)  compat-of-matched="
              f"{pct(c['compat_of_matched'])}  recall={pct(c['recall_of_compat'])}")
    for w in (1, 2, 4, 6, 8):
        c = pooled_history_collisions(w)
        print(f"  window={w}  pooled direction-invisible="
              f"{pct(c['direction_invisible_frac'])}"
              f"  order-aware dir-acc(e=1/4)={pct(window_direction_accuracy(w, F(1, 4)))}"
              f"  dir-acc(e=2/5)={pct(window_direction_accuracy(w, F(2, 5)))}"
              f"  stale@3steps={pct(window_staleness(w, 3))}")


def table5_demos_buffer():
    print("== 5. Target demos (visual tie) and fixed-buffer trade-off ==")
    for n in (1, 2, 3, 5, 8, 12, 20, 40):
        pool = standard_pool(compat_relevant=n, visual_cr=F(1))
        c = summarise(pool, 5, cosine_score)
        p = summarise(pool, 5, weighted_score(F(3, 8)))
        print(f"  demos={n:2d}  cosine compat={pct(c['compat_frac'])}"
              f" util={float(c['utility']):+.2f}"
              f" maj={pct(majority_success(pool, 5, cosine_score))}"
              f" | phase compat={pct(p['compat_frac'])}"
              f" util={float(p['utility']):+.2f}"
              f" maj={pct(majority_success(pool, 5, weighted_score(F(3, 8))))}")
    rows = buffer_frontier(capacity=30)
    best_sum = max(rows, key=lambda r: r[1] + r[2])
    best_min = max(rows, key=lambda r: min(r[1], r[2]))
    print(f"  buffer30: max target+prior at t={best_sum[0]}"
          f" ({pct(best_sum[1])}/{pct(best_sum[2])}),"
          f" max min at t={best_min[0]} ({pct(best_min[1])}/{pct(best_min[2])})")
    for p in (F(1, 10), F(1, 5), F(3, 10)):
        t = next(t for t in range(31) if coverage_success(t, p) >= F(9, 10))
        print(f"  per-sample target coverage p={p}: t={t} slots for 90%,"
              f" prior success left={pct(coverage_success(30 - t, F(1, 10)))}")


def table6_granularity():
    print("== 6. Phase granularity P (appearance repeats every other phase) ==")
    for phases, q in ((2, F(1)), (4, F(3, 4)), (8, F(1, 2)), (16, F(1, 4))):
        pool = granularity_pool(phases, per_phase=6)
        r = (1 - q) / (phases - 1)
        cos = summarise(pool, 5, cosine_score)
        noisy = noisy_key_summary(pool, 5, F(1, 2), q, r)
        print(f"  P={phases:2d}  cosine compat={pct(cos['compat_frac'])}"
              f" | noisy key q={q} r={r}: compat={pct(noisy['compat_frac'])}"
              f" util={float(noisy['utility']):+.2f}")


def table7_shift():
    print("== 7. Appearance shift vs lambda (CR visual 1 -> 1/2 w.p. shift) ==")
    for shift in (F(0), F(1, 4), F(1, 2), F(3, 4), F(1)):
        row = []
        for lam in (F(0), F(1, 4), F(1, 2)):
            s = shift_summary(shift, lam)
            row.append(f"lam={lam}: compat={pct(s['compat_frac'])}"
                       f" util={float(s['utility']):+.2f}")
        print(f"  shift={str(shift):>4}  " + " | ".join(row))


def table8_metric():
    print("== 8. Neighbour compatible fraction vs majority success (k=5) ==")
    for frac in (F(3, 10), F(2, 5), F(1, 2), F(3, 5), F(7, 10), F(4, 5)):
        print(f"  f={str(frac):>4}  success h=1:{pct(success_from_compat_frac(frac))}"
              f"  h=2:{pct(success_from_compat_frac(frac, harm=2))}"
              f"  duplicates 1x5:{pct(duplicate_majority_success(1, 5, frac))}"
              f"  blocks 5x1:{pct(duplicate_majority_success(5, 1, frac))}")
    for harm in (F(1, 2), F(1), F(2), F(3)):
        print(f"  harm={harm}: break-even compatible fraction="
              f"{pct(breakeven_frac(harm))}")
    base = F(1, 2)
    for gain in (F(4, 25),):  # +16 points, as reported in the abstract
        print(f"  +16pts from f=1/2: success {pct(success_from_compat_frac(base))}"
              f" -> {pct(success_from_compat_frac(base + gain))} (h=1),"
              f" {pct(success_from_compat_frac(base, harm=2))}"
              f" -> {pct(success_from_compat_frac(base + gain, harm=2))} (h=2)")


if __name__ == "__main__":
    table1_alias()
    table2_lambda()
    table3_noisy_key()
    table4_keys()
    table5_demos_buffer()
    table6_granularity()
    table7_shift()
    table8_metric()
