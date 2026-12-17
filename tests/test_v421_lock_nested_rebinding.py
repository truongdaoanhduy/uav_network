"""Scenario symbols cannot be replaced by a later conditional module binding."""
import hashlib

import pytest

from scripts.maintenance.verify_symbol_bindings_v421 import checked_symbol_digest as symbol_digest


@pytest.mark.parametrize('replacement', [
    'if True:\n    locked = lambda: 2\n',
    'try:\n    locked = lambda: 2\nexcept Exception:\n    pass\n',
    'for locked in [2]:\n    pass\n',
    'if True:\n    from math import sin as locked\n',
    'if True:\n    def locked():\n        return 2\n',
    'if True:\n    del locked\n',
])
def test_conditional_rebinding_invalidates_symbol_lock(tmp_path, replacement):
    source = tmp_path / 'scenario.py'
    original = 'def locked():\n    return 1\n'
    source.write_text(original)
    before = symbol_digest(source, 'locked')
    assert before == hashlib.sha256(original.encode()).hexdigest()
    source.write_text(original + replacement)
    with pytest.raises(ValueError, match='binding|symbol'):
        symbol_digest(source, 'locked')


def test_local_shadowing_does_not_change_historical_module_symbol_hash(tmp_path):
    source = tmp_path / 'scenario.py'
    original = 'def locked():\n    return 1\n'
    source.write_text(original + 'def other():\n    locked = 2\n    return locked\n')
    assert symbol_digest(source, 'locked') == hashlib.sha256(original.encode()).hexdigest()
