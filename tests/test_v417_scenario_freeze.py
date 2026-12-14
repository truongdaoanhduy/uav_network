"""Scenario hashes protect environment behavior while learner code remains editable."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.maintenance.verify_scenario_lock_v417 import check_lock, symbol_digest


class ScenarioLockTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root/'env').mkdir()
        (self.root/'env/world.py').write_text('PHYSICS = 1\n')
        (self.root/'learner.py').write_text('CAP = .1\n\ndef train():\n    return 1\n')
        self.lock = {'schema':'V417_SCENARIO_LOCK_V1',
            'frozen_prefixes':['env'], 'source_suffixes':['.py'],
            'files':{'env/world.py':hashlib.sha256(b'PHYSICS = 1\n').hexdigest()},
            'symbols':[{'path':'learner.py','name':'CAP',
                'sha256':symbol_digest(self.root/'learner.py','CAP')}]}
        self.path = self.root/'lock.json'
        self.save()

    def save(self):
        self.path.write_text(json.dumps(self.lock))

    def test_unchanged_scenario_passes(self):
        self.assertEqual(check_lock(self.root,self.path),[])

    def test_modified_environment_is_rejected(self):
        (self.root/'env/world.py').write_text('PHYSICS = 2\n')
        self.assertTrue(any('changed' in x for x in check_lock(self.root,self.path)))

    def test_missing_environment_is_rejected(self):
        (self.root/'env/world.py').unlink()
        self.assertTrue(any('missing' in x for x in check_lock(self.root,self.path)))

    def test_added_environment_source_is_rejected(self):
        (self.root/'env/new_phy.py').write_text('NEW = 1\n')
        self.assertTrue(any('unlocked' in x for x in check_lock(self.root,self.path)))

    def test_algorithm_change_does_not_unlock_physics(self):
        (self.root/'learner.py').write_text('CAP = .1\n\ndef train():\n    return 2\n')
        self.assertEqual(check_lock(self.root,self.path),[])

    def test_shared_file_physical_constant_change_is_rejected(self):
        (self.root/'learner.py').write_text('CAP = .5\n\ndef train():\n    return 1\n')
        self.assertTrue(any('symbol changed' in x for x in check_lock(self.root,self.path)))

    def test_manifest_path_escape_is_rejected(self):
        self.lock['files']['../outside.py'] = '0'*64
        self.save()
        with self.assertRaisesRegex(ValueError,'Unsafe'):
            check_lock(self.root,self.path)

    def test_actual_repository_lock_passes(self):
        root = Path(__file__).resolve().parents[1]
        from scripts.maintenance.verify_scenario_lock_v418 import check_lock as active_check
        self.assertEqual(active_check(root,root/'research/zhang_xue/SCENARIO_LOCK_V418.json'),[])


if __name__ == '__main__':
    unittest.main()
