"""Protocol outcome tests using the actual preserved timeout evidence."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

PROJECT = Path('/mnt/bn/embodied-lf3/masiyuan/qwen_pixel')
BASE = PROJECT / 'benchmarks/five_suite_20261128'
sys.path.insert(0, str(BASE))
from execution_budget_verdict import confirmed_budget_failure


class BudgetEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.case_id = 'editval_magicbrush_dev_417832_1'
        self.original = BASE / 'runs/editval200_v1/Qwen-Pixel-SFT-27B/cases' / self.case_id
        self.task = next(r for r in map(json.loads, (BASE / 'inputs/editval200_v1/tasks.jsonl').read_text().splitlines())
                         if r['id'] == self.case_id)
        self.generation = json.loads((self.original / 'result.json').read_text())
        self.temp = tempfile.TemporaryDirectory(dir=BASE / 'runtime/tmp')
        self.folder = Path(self.temp.name) / self.case_id
        shutil.copytree(self.original, self.folder)

    def tearDown(self):
        self.temp.cleanup()

    def test_verified_timeout_is_protocol_failure_without_semantic_grade(self):
        result = confirmed_budget_failure(self.task, self.generation, self.folder)
        self.assertEqual(result['status'], 'execution_budget_failure')
        self.assertFalse(result['semantic_quality_judged'])
        self.assertFalse(result['image_pass'])

    def test_missing_replay_stays_unknown(self):
        (self.folder / 'execution_retry_v1.json').unlink()
        self.assertIsNone(confirmed_budget_failure(self.task, self.generation, self.folder))

    def test_changed_code_invalidates_evidence(self):
        with (self.folder / 'program.py').open('a') as stream:
            stream.write('\n# changed after execution\n')
        self.assertIsNone(confirmed_budget_failure(self.task, self.generation, self.folder))

    def test_different_budget_invalidates_evidence(self):
        path = self.folder / 'execution_retry_v1.json'
        receipt = json.loads(path.read_text())
        receipt['timeout_seconds'] = 120
        path.write_text(json.dumps(receipt))
        self.assertIsNone(confirmed_budget_failure(self.task, self.generation, self.folder))

    def test_incomplete_model_response_stays_unknown(self):
        generation = dict(self.generation)
        generation['call_metadata'] = {**generation['call_metadata'], 'truncated': True}
        self.assertIsNone(confirmed_budget_failure(self.task, generation, self.folder))


if __name__ == '__main__':
    unittest.main()
