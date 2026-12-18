import unittest
from scripts.experiments.tutor_sentence.objective import focus, plan


class TestSentenceWeighting(unittest.TestCase):
    def setUp(self):
        self.t = dict(prompt=[31, 32, 33], opening=[10, 11],
                      target=[40, 41, 42, 43, 44, 151645],
                      role=[0, 0, 1, 2, 2, 2])

    def test_first_prediction_follows_opening(self):
        x, cut, targets, weights = plan(self.t, 'O+')
        self.assertEqual(x[cut], 11)
        self.assertEqual(x[cut+1:], targets[:-1])
        self.assertEqual(len(x)-cut, len(targets))
        self.assertNotIn(151645, x)
        self.assertEqual(targets[-1], 151645)
        self.assertEqual(weights, [1/6]*6)

    def test_localization(self):
        expected = {'A': (1,0,0), 'H': (1,0,0), 'X': (1,0,0),
                    'O': (0,1,0), 'O+': (0,0,0), 'MDU': (0,0,1),
                    'HAU': (1,0,1), 'AM': (1,0,1)}
        for k, expected_mask in expected.items():
            self.assertEqual(focus(k), expected_mask)
            _, _, _, weights = plan(self.t, k)
            self.assertAlmostEqual(sum(weights), 1)
            self.assertTrue(all(v>0 for v in weights))
            for r,v in zip(self.t['role'],weights):
                self.assertEqual(v/min(weights), 4 if expected_mask[r] else 1)

    def test_bad_masks_rejected(self):
        for val in [[0,0,0,2,2,2], [0,1,0,2,2,2], [0,1,2]]:
            with self.assertRaises(AssertionError):
                plan(dict(self.t, role=val), 'O+')
        with self.assertRaises(AssertionError):
            plan(dict(self.t, target=[1]*6), 'O+')
        with self.assertRaises(AssertionError):
            plan(self.t, 'arbitrary')

    def test_same_labels_when_grade_changes(self):
        baseline=plan(self.t, 'O+')
        for code in ['AH','M','X','D','U','O']:
            data=plan(self.t, code)
            self.assertEqual(data[:3], baseline[:3])
            self.assertNotEqual(data[3], baseline[3])


if __name__=='__main__':
    unittest.main()
