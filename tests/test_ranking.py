"""Hand-audited ranking metrics, eligibility, ties and cold cohorts."""
from copy import deepcopy
import unittest

import numpy as np

from ml.ranking import evaluate_ranking
from ml.recommend import precision_at_k, recall_at_k, cold_start_users


class RankingTests(unittest.TestCase):
    def test_hand_calculated_macro_micro_fixed_and_available_denominators(self):
        training = [[1,0,0,0], [1,1,0,0], [1,1,1,1], [0,0,0,0]]
        heldout = [[0,1,0,0], [0,0,1,1], [0,0,0,0], [0,0,0,0]]
        scores = [[99,4,3,2], [99,99,2,1], [1,1,1,1], [1,1,1,1]]
        report = evaluate_ranking(training, heldout, scores, k=3)
        a = report['overall']
        self.assertEqual(a['users'], 4)
        self.assertEqual(a['eligible_users'], 2)
        self.assertEqual(a['excluded_no_holdout'], 2)
        self.assertEqual((a['hits'], a['heldout_positives'], a['fixed_slots'], a['returned_slots']), (3,3,6,5))
        self.assertEqual(a['short_lists'], 1)
        self.assertEqual(a['precision_at_k'], .5)
        self.assertAlmostEqual(a['precision_available_macro'], 2/3)
        self.assertEqual(a['recall_macro'], 1.)
        self.assertEqual(a['recall_micro'], 1.)
        self.assertEqual(a['hit_rate'], 1.)

    def test_macro_and_micro_recall_are_distinct(self):
        report = evaluate_ranking([[0,0,0], [0,0,0]], [[1,0,0], [1,1,0]], [[3,2,1], [3,2,1]], 1)
        self.assertEqual(report['overall']['recall_macro'], .75)
        self.assertAlmostEqual(report['overall']['recall_micro'], 2/3)

    def test_ties_are_item_index_ascending_and_seen_items_are_excluded(self):
        report = evaluate_ranking([[1,0,0,0,0]], [[0,0,1,0,0]], [[100,0,0,0,0]], 2)
        self.assertEqual(report['users'][0]['top_indices'], [1,2])
        self.assertEqual(report['users'][0]['hits'], 1)

    def test_negative_and_all_zero_scores_are_valid_without_positive_only_filtering(self):
        for scores in ([0,0,0], [-5,-2,-1]):
            row = evaluate_ranking([[0,1,0]], [[1,0,0]], [scores], 3)['users'][0]
            self.assertEqual(set(row['top_indices']), {0,2})
            self.assertEqual(row['hits'], 1)

    def test_k_larger_than_catalog_keeps_fixed_k_and_separate_available_precision(self):
        result = evaluate_ranking([[1,0]], [[0,1]], [[9,1]], 10)['overall']
        self.assertEqual(result['precision_at_k'], .1)
        self.assertEqual(result['precision_available_macro'], 1.)
        self.assertEqual(result['returned_slots'], 1)
        self.assertEqual(result['fixed_slots'], 10)

    def test_empty_holdout_and_exhausted_catalog_are_undefined_not_zero(self):
        report = evaluate_ranking([[1,1]], [[0,0]], [[1,1]], 1)
        self.assertEqual(report['users'][0]['top_indices'], [])
        for key in ('precision_at_k', 'precision_available_macro', 'recall_macro', 'recall_micro', 'hit_rate'):
            self.assertIsNone(report['overall'][key])
        self.assertEqual(cold_start_users([[1,1]], [[0,0]], [[1,1]]), (None,0))
        self.assertIsNone(precision_at_k([[1,1]], [[0,0]], [[1,1]]))
        self.assertIsNone(recall_at_k([[1,1]], [[0,0]], [[1,1]]))

    def test_no_hits_is_real_zero_when_cohort_is_evaluable(self):
        a = evaluate_ranking([[0,0]], [[0,1]], [[2,1]], 1)['overall']
        self.assertEqual(a['precision_at_k'], 0.)
        self.assertEqual(a['recall_micro'], 0.)

    def test_degree_cohorts_are_disjoint_and_cold_is_zero_plus_sparse(self):
        report = evaluate_ranking([[0,0,0,0], [1,0,0,0], [1,1,0,0], [1,1,1,0]],
                                  [[1,0,0,0], [0,1,0,0], [0,0,1,0], [0,0,0,1]], np.ones((4,4)), 1)
        c = report['cohorts']
        self.assertEqual([c[name]['users'] for name in ('zero','sparse','warm','cold')], [1,2,1,3])
        self.assertEqual(sum(c[name]['eligible_users'] for name in ('zero','sparse','warm')), 4)
        self.assertEqual(c['cold']['hits'], c['zero']['hits']+c['sparse']['hits'])
        self.assertEqual(cold_start_users([[0,0],[1,0]], [[1,0],[0,1]], [[2,1],[2,1]], 1, 1), (1.,1))

    def test_wrappers_use_same_primary_precision_micro_recall_and_eligible_cold_count(self):
        tr, te, scores = [[0,0,0],[1,0,0],[1,1,1]], [[1,1,0],[0,1,0],[0,0,0]], np.ones((3,3))
        result = evaluate_ranking(tr, te, scores, 1)
        self.assertEqual(precision_at_k(tr, te, scores, 1), result['overall']['precision_at_k'])
        self.assertEqual(recall_at_k(tr, te, scores, 1), result['overall']['recall_micro'])
        self.assertEqual(cold_start_users(tr, te, scores, 1), (1.,2))

    def test_integer_scores_sort_without_overflow_or_loss_of_precision(self):
        for scores in (np.array([[2**63-1,2**63-2]], dtype=np.int64),
                       np.array([[2**64-1,2**64-2]], dtype=np.uint64),
                       np.array([[-2**63,-2**63+1]], dtype=np.int64)):
            expected = [0] if scores[0,0] > scores[0,1] else [1]
            self.assertEqual(evaluate_ranking([[0,0]], [[1,1]], scores, 1)['users'][0]['top_indices'], expected)

    def test_python_and_numpy_integer_options_and_boolean_masks(self):
        a = evaluate_ranking([[False,False]], [[True,False]], [[2.,1.]], np.int64(1), cold_threshold=np.int64(2))
        self.assertEqual(a['overall']['precision_at_k'], 1.)

    def test_independent_python_reference_ranks_and_reconciles_all_totals(self):
        rng = np.random.default_rng(9)
        training = rng.integers(0,2,(9,8))
        heldout = rng.integers(0,2,(9,8))*(1-training)
        scores = rng.integers(-2,3,(9,8))
        report = evaluate_ranking(training, heldout, scores, 3)
        hits, positives, precisions, recalls = 0,0,[],[]
        for i, row in enumerate(report['users']):
            expected = sorted([j for j in range(8) if training[i,j] == 0], key=lambda j:(-int(scores[i,j]),j))[:3]
            self.assertEqual(row['top_indices'], expected)
            hit = sum(int(heldout[i,j]) for j in expected)
            self.assertEqual(row['hits'], hit)
            if heldout[i].sum():
                hits += hit
                positives += int(heldout[i].sum())
                precisions.append(hit/3)
                recalls.append(hit/int(heldout[i].sum()))
        self.assertAlmostEqual(report['overall']['precision_at_k'], sum(precisions)/len(precisions))
        self.assertAlmostEqual(report['overall']['recall_macro'], sum(recalls)/len(recalls))
        self.assertEqual(report['overall']['recall_micro'], hits/positives)

    def test_scores_and_training_alone_determine_ranks_and_degree_cohorts(self):
        training = [[1,0,0],[0,1,0]]
        scores = [[0,3,2],[2,0,3]]
        left = evaluate_ranking(training, [[0,1,0],[1,0,0]], scores, 1)
        right = evaluate_ranking(training, [[0,0,1],[0,0,1]], scores, 1)
        self.assertEqual([r['top_indices'] for r in left['users']], [r['top_indices'] for r in right['users']])
        self.assertEqual([r['training_interactions'] for r in left['users']], [r['training_interactions'] for r in right['users']])

    def test_inputs_and_returned_results_do_not_alias(self):
        tr, te, s = np.array([[0,1]]), np.array([[1,0]]), np.array([[2.,1.]])
        before = deepcopy((tr,te,s))
        result = evaluate_ranking(tr,te,s,1)
        result['users'][0]['top_indices'][0] = 1
        self.assertEqual(evaluate_ranking(tr,te,s,1)['users'][0]['top_indices'], [0])
        for old, new in zip(before,(tr,te,s)):
            np.testing.assert_array_equal(old,new)

    def test_invalid_k_threshold_shape_and_types_are_rejected(self):
        for key in ('k','cold_threshold'):
            for value in (0,-1,True,1.,'1',None):
                with self.subTest(key=key,value=value), self.assertRaises(ValueError):
                    evaluate_ranking([[0]],[[1]],[[1]],**{key:value})
        for tr, te, s in (([],[],[]), ([0],[1],[1]), ([[]],[[]],[[]]), ([[0]],[[1,0]],[[1]]),
                          ([['0']],[[1]],[[1]]), ([[.5]],[[0]],[[1]]), ([[np.nan]],[[0]],[[1]]),
                          ([[0]],[[2]],[[1]]), ([[0]],[[np.inf]],[[1]]), ([[0]],[[1]],[['1']]),
                          ([[0]],[[1]],[[True]]), ([[0]],[[1]],[[1j]]), ([[0]],[[1]],[[np.nan]])):
            with self.subTest(tr=tr,te=te,s=s), self.assertRaises(ValueError):
                evaluate_ranking(tr,te,s)

    def test_overlapping_labels_and_nonfinite_seen_item_scores_fail(self):
        with self.assertRaises(ValueError):
            evaluate_ranking([[1]],[[1]],[[1]])
        for score in (np.nan,np.inf,-np.inf):
            with self.subTest(score=score), self.assertRaises(ValueError):
                evaluate_ranking([[1,0]],[[0,1]],[[score,1]])


if __name__ == '__main__':
    unittest.main()
