"""Tests of stage F, the second robot. Run from the repo root: .venv/Scripts/python.exe -I -m pytest experiments/step7_humanoid -q"""
from h1 import chosen


def test_the_pushes_chosen_are_those_with_falls_closest_to_a_half_a_quarter_and_three_quarters_of_the_30_runs():
    assert chosen([0, 1, 7, 9, 22, 28]) == [1.5, 2.0, 2.5]          # the G1's scan, pushes of 0.5 to 3 m/s: 9, 7 and 22 falls
    assert chosen([0, 0, 0, 14, 16, 30]) == [1.5, 2.0, 2.5]         # ties: the weaker push for the half, then the push nearest to that one
    assert chosen([0, 0, 0, 0, 2, 20]) == [2.0, 2.5, 3.0]           # no push is taken twice
