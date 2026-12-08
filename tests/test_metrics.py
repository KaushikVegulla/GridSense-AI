"""Unit tests for the official metric helpers in common/metrics.py."""
import numpy as np
import pytest

from common.metrics import mae, macro_f1, wape


def test_wape_perfect_and_known_value():
    y = np.array([100.0, 200.0, 300.0])
    assert wape(y, y) == 0.0
    # |10| + |0| + |-30| = 40 over sum|y| = 600
    assert wape(y, np.array([110.0, 200.0, 270.0])) == np.float64(40.0 / 600.0)


def test_mae_known_value():
    assert mae(np.array([1.0, 2.0, 3.0]), np.array([1.0, 4.0, 3.0])) == np.float64(2.0 / 3.0)


def test_macro_f1_perfect_and_known_value():
    y_true = np.array([0, 0, 1, 1, 2, 2])
    assert macro_f1(y_true, y_true) == 1.0
    y_pred = np.array([0, 0, 1, 0, 0, 0])
    # class 0: P=2/5, R=1   -> F1 = 4/7
    # class 1: P=1,   R=1/2 -> F1 = 2/3
    # class 2: no true positives -> F1 = 0
    expected = (4.0 / 7.0 + 2.0 / 3.0 + 0.0) / 3.0
    assert macro_f1(y_true, y_pred) == pytest.approx(expected)
