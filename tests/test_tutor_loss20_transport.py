"""Check the local experiment registry without contacting any device."""

from scripts.experiments.tutor_loss20 import R, O, batch, remote


def test_all_dispatch_lanes_share_one_transport_registry():
    assert remote.LANES is batch.LANES
    assert len(set(batch.LANES.values())) == len(batch.LANES) == 11
    assert remote.allowed_root(R)
    assert batch.LANES["z"] == "word"
    assert remote.allowed_root(O / "tutor_word20_20261220_r1")
    for name in batch.LANES.values():
        assert remote.allowed_root(O / ("tutor_" + name + "20_20261220_r1"))


def test_transport_rejects_unknown_and_misplaced_project_names(tmp_path):
    assert not remote.allowed_root(O / "tutor_unknown20_20261220_r1")
    assert not remote.allowed_root(O / "tutor_word20_20261220_r2")
    assert not remote.allowed_root(tmp_path / R.name)
    assert not remote.allowed_root(tmp_path / "tutor_word20_20261220_r1")
    assert not remote.allowed_root(O / "other" / R.name)
