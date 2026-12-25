"""CPU only. Exercise the actual frozen training panel when locally available."""

import json
import unittest
from copy import deepcopy

from scripts.experiments.teachcheck import panel as p


@unittest.skipUnless(all(f.is_file() for f in p.PINS), 'requires local LongTutor archives')
class TestTeacherPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.probes, cls.changes, cls.summary = p.build()
        cls.fit = p.rows(p.C/'fit.jsonl')
        cls.drafts = p.rows(p.DK/'draft.jsonl')

    def test_probe_has_no_direct_ce_target(self):
        self.assertEqual(len(self.probes), 128)
        for i,x in enumerate(self.probes):
            self.assertEqual(x['i'],i)
            self.assertNotIn('content',x)
            self.assertEqual(x['response'],p.engine().decode(x['tokens']))
            for field, tokens in [('public','prompt'),('old_teacher','old_teacher_tokens'),('teacher','teacher_tokens')]:
                self.assertEqual(p.prompt(x[field]),x[tokens])

    def test_alignment_history_not_intervention(self):
        self.assertEqual([x['row'] for x in self.changes],[43])
        event = self.changes[0]['omitted'][0]
        self.assertIn(event,p.card(dict(public=self.changes[0]['old420']))['可引用历史'])
        for field in ('public','teacher','old_teacher'):
            self.assertNotIn(event,p.card(dict(public=self.probes[42][field]))['可引用历史'])

    def test_draft_wrong_prompt_fails(self):
        draft = deepcopy(self.drafts[42])
        draft['prompt']=p.prompt(self.changes[0]['old420'])
        with self.assertRaises(AssertionError):
            p.verified_draft(self.fit[42],draft)

    def test_intermediate_eos_fails(self):
        draft = deepcopy(self.drafts[0])
        draft['tokens'][1]=151645
        draft['content']=p.engine().decode(draft['tokens'])
        with self.assertRaises(AssertionError):
            p.verified_draft(self.fit[0],draft)

    def test_same_time_fails(self):
        row = deepcopy(self.fit[0])
        old = p.card(row)
        first=old['可引用历史'][0]
        current=p.time_of(p.header(row)).isoformat()
        updated=deepcopy(old)
        updated['可引用历史'][0]=first.replace(p.time_of(first).isoformat(),current)
        msg = row['public'][1]
        msg['content']=msg['content'].replace(json.dumps(old,ensure_ascii=False),json.dumps(updated,ensure_ascii=False))
        self.assertEqual(p.card(row),updated)
        with self.assertRaises(AssertionError):
            p.public_check(row)

    def test_repeat_output(self):
        self.assertEqual(self.summary['teacher_C_explicit_ids']['dev_people'],33)
        self.assertEqual(self.summary['visible']['events'],309)
        self.assertEqual(self.summary['cached_SFT420']['eos'],110)
        self.assertEqual(self.summary['cached_SFT420']['cap'],19)


if __name__=='__main__':
    unittest.main()
