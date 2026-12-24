import unittest
from fractions import Fraction as F

from phasereplay.core import (
    alias_pool, binom_pmf, breakeven_frac, buffer_frontier, coverage_success,
    cosine_score, demo_pool, duplicate_majority_success,
    elapsed_aggregate_census, expected_counts, granularity_pool,
    hypergeom_pmf, majority_success, noisy_key_summary,
    pooled_history_collisions, shift_summary, standard_pool,
    success_from_compat_frac, summarise, topk_distribution,
    weighted_score, window_direction_accuracy, window_staleness,
)


class TestDistributions(unittest.TestCase):
    def test_binom_sums_to_one(self):
        self.assertEqual(sum(binom_pmf(9, F(1, 3)).values()), 1)

    def test_hypergeom_sums_to_one(self):
        self.assertEqual(sum(hypergeom_pmf(30, 10, 5).values()), 1)

    def test_topk_distribution_sums_to_one_and_counts_k(self):
        pool = alias_pool(20, 10, 60)
        dist = topk_distribution(pool, 5, cosine_score)
        self.assertEqual(sum(dist.values()), 1)
        for counts in dist:
            self.assertEqual(sum(counts), 5)

    def test_expected_counts_match_distribution(self):
        pool = alias_pool(7, 5, 9)
        exp = expected_counts(pool, 4, cosine_score)
        dist = topk_distribution(pool, 4, cosine_score)
        for i, t in enumerate(pool):
            mean = sum(c[i] * p for c, p in dist.items())
            self.assertEqual(exp[t[0]], mean)


class TestAlias(unittest.TestCase):
    def test_incompatible_fraction_is_alias_share_of_tie_group(self):
        s = summarise(alias_pool(20, 10, 60), 5, cosine_score)
        self.assertEqual(s["compat_frac"], F(2, 3))

    def test_no_alias_no_incompatible(self):
        s = summarise(alias_pool(20, 0, 60), 5, cosine_score)
        self.assertEqual(s["compat_frac"], 1)

    def test_larger_k_same_fraction_better_majority(self):
        pool = alias_pool(20, 10, 60)
        fracs = {summarise(pool, k, cosine_score)["compat_frac"]
                 for k in (1, 3, 5, 9)}
        self.assertEqual(fracs, {F(2, 3)})
        self.assertLess(majority_success(pool, 1, cosine_score),
                        majority_success(pool, 9, cosine_score))


class TestLambda(unittest.TestCase):
    def test_small_lambda_does_nothing(self):
        pool = standard_pool()
        for lam in (F(0), F(1, 8)):
            self.assertEqual(summarise(pool, 5, weighted_score(lam))["compat_frac"], 0)

    def test_compat_monotone_utility_inverted_u(self):
        pool = standard_pool()
        lams = [F(0), F(1, 4), F(3, 8), F(1, 2), F(5, 8), F(2)]
        rows = [summarise(pool, 5, weighted_score(l)) for l in lams]
        compat = [r["compat_frac"] for r in rows]
        self.assertEqual(compat, sorted(compat))
        utils = [r["utility"] for r in rows]
        self.assertEqual(max(utils), utils[2])  # peak at lambda = 3/8
        self.assertGreater(utils[2], utils[-1])

    def test_phase_only_is_compat_perfect_but_utility_poor(self):
        pool = standard_pool()
        s = summarise(pool, 5, weighted_score(F(10)))
        self.assertEqual(s["compat_frac"], 1)
        self.assertLess(s["utility"],
                        summarise(pool, 5, weighted_score(F(3, 8)))["utility"])


class TestNoisyKey(unittest.TestCase):
    def setUp(self):
        self.pool = standard_pool(compat_relevant=4, alias=8,
                                  compat_irrelevant=12, incompat_irrelevant=12)

    def test_perfect_key(self):
        s = noisy_key_summary(self.pool, 5, F(3, 8), F(1), F(0))
        self.assertEqual(s["compat_frac"], F(4, 5))

    def test_false_matches_hurt_more_than_missed_matches(self):
        miss = noisy_key_summary(self.pool, 5, F(3, 8), F(1, 2), F(0))
        false = noisy_key_summary(self.pool, 5, F(3, 8), F(1), F(1, 2))
        self.assertGreater(miss["compat_frac"], false["compat_frac"])


class TestElapsedPooledWindow(unittest.TestCase):
    def test_speed_warp_destroys_elapsed_key(self):
        calm = elapsed_aggregate_census((12,))
        warped = elapsed_aggregate_census((6, 12, 24))
        self.assertGreater(calm["compat_of_matched"], warped["compat_of_matched"])
        self.assertEqual(warped["compat_of_matched"], F(1, 2))

    def test_pooled_history_cannot_see_direction(self):
        c = pooled_history_collisions(8)
        self.assertEqual(c["pooled_classes"], 9)
        self.assertEqual(c["direction_invisible_frac"], F(15, 16))

    def test_single_frame_no_direction_window_helps(self):
        self.assertEqual(window_direction_accuracy(1, F(1, 4)), F(1, 2))
        self.assertGreater(window_direction_accuracy(8, F(1, 4)),
                           window_direction_accuracy(2, F(1, 4)))

    def test_staleness(self):
        self.assertEqual(window_staleness(8, 3), F(5, 8))
        self.assertEqual(window_staleness(4, 9), 0)


class TestDemosBuffer(unittest.TestCase):
    def test_phase_gain_persists_but_cosine_catches_up(self):
        gains = []
        for n in (3, 12, 40):
            pool = standard_pool(compat_relevant=n, visual_cr=F(1))
            c = summarise(pool, 5, cosine_score)["compat_frac"]
            p = summarise(pool, 5, weighted_score(F(3, 8)))["compat_frac"]
            gains.append(p - c)
        self.assertGreater(gains[0], gains[2])

    def test_buffer_tradeoff(self):
        rows = buffer_frontier(capacity=30)
        self.assertEqual(rows[0][1], 0)
        self.assertEqual(rows[-1][2], 0)
        self.assertLess(rows[5][1], rows[25][1])
        self.assertGreater(rows[5][2], rows[25][2])

    def test_better_target_samples_save_prior_domain(self):
        def slots_for(p, target=F(9, 10), capacity=30):
            return next(t for t in range(capacity + 1)
                        if coverage_success(t, p) >= target)
        weak, strong = slots_for(F(1, 10)), slots_for(F(1, 5))
        self.assertGreater(weak, strong)
        self.assertLess(coverage_success(30 - weak, F(1, 10)),
                        coverage_success(30 - strong, F(1, 10)))


class TestGranularityShiftMetric(unittest.TestCase):
    def test_cosine_compat_is_two_over_phases(self):
        for phases in (2, 4, 8, 16):
            s = summarise(granularity_pool(phases), 5, cosine_score)
            self.assertEqual(s["compat_frac"], F(2, phases))

    def test_shift_cliff_and_lambda_threshold(self):
        self.assertEqual(shift_summary(F(1), F(0))["compat_frac"], 0)
        self.assertEqual(shift_summary(F(1), F(1, 4))["compat_frac"], 0)
        self.assertEqual(shift_summary(F(1), F(1, 2))["compat_frac"], F(1, 2))
        self.assertGreater(shift_summary(F(1, 2), F(1, 2))["compat_frac"],
                           shift_summary(F(1, 2), F(0))["compat_frac"])

    def test_breakeven_frac(self):
        self.assertEqual(breakeven_frac(1), F(1, 2))
        self.assertEqual(breakeven_frac(2), F(2, 3))
        self.assertLess(success_from_compat_frac(F(3, 5), harm=2), F(1, 2))

    def test_duplicates_flatten_majority(self):
        indep = duplicate_majority_success(5, 1, F(7, 10))
        dup = duplicate_majority_success(1, 5, F(7, 10))
        self.assertEqual(dup, F(7, 10))
        self.assertGreater(indep, dup)
        # Below break-even, duplicates help by the same flattening.
        self.assertGreater(duplicate_majority_success(1, 5, F(3, 10)),
                           duplicate_majority_success(5, 1, F(3, 10)))


if __name__ == "__main__":
    unittest.main()
