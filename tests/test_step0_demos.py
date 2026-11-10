import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location("step0_demos", Path(__file__).parents[1] / "scripts" / "step0_demos.py")
step0_demos = importlib.util.module_from_spec(spec)
spec.loader.exec_module(step0_demos)


def test_a_download_that_brings_no_demos_is_an_error_with_the_tools_message(tmp_path, monkeypatch):
    monkeypatch.setattr(step0_demos, "DEMOS", tmp_path)
    failed = lambda *a, **kw: SimpleNamespace(stdout="", stderr="No module named 'mani_skill'")
    with pytest.raises(RuntimeError, match="demos of PickCube-v1 did not download.*No module named 'mani_skill'"):
        step0_demos.download("PickCube-v1", run=failed)


def test_demos_already_on_disk_are_not_downloaded_again(tmp_path, monkeypatch):
    monkeypatch.setattr(step0_demos, "DEMOS", tmp_path)
    (tmp_path / "PickCube-v1").mkdir()
    calls = []
    step0_demos.download("PickCube-v1", run=lambda *a, **kw: calls.append(a))
    assert calls == []
