import importlib.util
from pathlib import Path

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
