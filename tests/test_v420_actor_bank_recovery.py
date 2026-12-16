import shutil
from tests.test_v419_actor150_bank_and_selection import _Mock,_bank


def test_unmanifested_committed_actor_is_quarantined_before_resume(tmp_path):
    agent=_Mock();bank=_bank(tmp_path/'bank',stride=2)
    bank.capture(agent,step=0,updates=0,completed_episodes=0)
    orphan=bank.root/'actor_step00000002.pt'
    shutil.copyfile(bank.root/'actor_step00000000.pt',orphan)
    recovered=_bank(bank.root,resume=0,stride=2)
    assert not orphan.exists()
    assert list(bank.root.glob('orphaned_after_resume_at_00000000_*/actor_step00000002.pt'))
    assert recovered.capture(agent,step=2,updates=8,completed_episodes=1)
