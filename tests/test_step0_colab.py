import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("step0_colab", Path(__file__).parents[1] / "scripts" / "step0_colab.py")
step0_colab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(step0_colab)


def test_training_speed_reads_the_last_fast_reading():
    log = " 10%|#  | 100/1000 [00:20<03:00,  5.00it/s, loss=0.5]\n100%|###| 1000/1000 [02:05<00:00,  8.00it/s, loss=0.1]"
    out = step0_colab.training_speed(log, iters=1000, wall=185.0)
    assert out == {"iters_per_s": 8.0, "projected_hours_for_30k_iters": 1.04, "setup_and_two_evals_seconds": 60}


def test_training_speed_reads_a_slow_reading_in_seconds_per_iteration():
    out = step0_colab.training_speed("100%|###| 10/10 [00:40<00:00,  4.00s/it, loss=0.9]", iters=10, wall=50.0)
    assert out["iters_per_s"] == 0.25 and out["projected_hours_for_30k_iters"] == 33.33


def test_training_speed_is_empty_when_the_log_has_no_reading():
    assert step0_colab.training_speed("Traceback (most recent call last)", iters=1000, wall=5.0) == {}


def _software_renderer_installed():
    try:
        from catch.laptop import software_vulkan
        return bool(software_vulkan())
    except RuntimeError:
        return False


@pytest.mark.sim
@pytest.mark.skipif(sys.platform != "linux" or not _software_renderer_installed(),
                    reason="needs Linux with the package mesa-vulkan-drivers")
def test_render_check_uses_the_cpu_renderer_when_asked_even_where_pytorch_sees_a_gpu(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in ("CUDA_VISIBLE_DEVICES", "VK_ICD_FILENAMES")}
    env["CATCH_SOFTWARE_RENDERING"] = "1"
    script = Path(__file__).parents[1] / "scripts" / "step0_colab.py"
    subprocess.run([sys.executable, str(script), "render", "--backend", "physx_cpu", "--num-envs", "1", "--steps", "2",
                    "--out", str(tmp_path)], env=env, capture_output=True)
    result = json.loads((tmp_path / "render.json").read_text())
    assert "error" not in result, result["error"][-400:]
