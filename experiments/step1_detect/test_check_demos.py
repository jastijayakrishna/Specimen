from types import SimpleNamespace

import pytest

from experiments.step1_detect import check_demos


def test_a_download_that_brings_no_demos_is_an_error_with_the_tools_message(tmp_path, monkeypatch):
    monkeypatch.setattr(check_demos, "DEMOS", tmp_path)
    failed = lambda *a, **kw: SimpleNamespace(stdout="", stderr="No module named 'mani_skill'")
    with pytest.raises(RuntimeError, match="demos of PickCube-v1 did not download.*No module named 'mani_skill'"):
        check_demos.download("PickCube-v1", run=failed)


def test_demos_already_on_disk_are_not_downloaded_again(tmp_path, monkeypatch):
    monkeypatch.setattr(check_demos, "DEMOS", tmp_path)
    (tmp_path / "PickCube-v1").mkdir()
    calls = []
    check_demos.download("PickCube-v1", run=lambda *a, **kw: calls.append(a))
    assert calls == []
