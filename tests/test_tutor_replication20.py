"""Tests for the local old/new-run boundary, independent of any model or SDK."""
from copy import deepcopy
from unittest import TestCase
from scripts.experiments.tutor_loss20 import replication as r


class ReplicationTests(TestCase):
    def test_short_batch_matches_across_two_cards(self):
        x=[dict(steps=1,n=4,student="s",sha="f",device=v) for v in (1,1,2)]
        self.assertEqual(r.initial(x)["answers"],"f")
        for k,v in (("steps",2),("device",1),("n",140),("sha","g"),("student","t")):
            bad=deepcopy(x)
            bad[-1][k]=v
            with self.assertRaises(AssertionError):
                r.initial(bad)

    def test_conditions_must_match_everywhere_but_trajectory_can_change(self):
        a=[dict(id=i,prompt="prompt",teacher="teacher",gold=[10],weight=0.5,keep=[1],
                tokens=[1,2],ce=1,kl=0.1,ce_gradient=[1],kl_gradient=[1,2]) for i in range(128)]
        b=deepcopy(a)
        b[4]["ce_gradient"]=[2]
        b[-1]["tokens"]=[2,3]
        s=r.step_differences(a,b)
        self.assertTrue(s[3]["same_ce_grad"])
        self.assertFalse(s[4]["same_ce_grad"])
        self.assertFalse(s[-1]["same_tokens"])
        for n,k in ((127,"teacher"),(2,"ce_gradient"),(3,"tokens"),(95,"gold"),(4,"id"),(5,"prompt")):
            bad=deepcopy(b)
            bad[n][k]="different"
            with self.assertRaises(AssertionError):
                r.step_differences(a,bad)

    def test_truncating_matches_is_forbidden(self):
        with self.assertRaises(ValueError):
            r.same_conditions([{"id": 1}],[{"id": 1},{"id": 2}],("id",))
