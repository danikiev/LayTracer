r"""Tests of the velocity model arrays and of the helper that builds gradient layers."""

import math

import numpy as np
import pandas as pd
import pytest

from laytracer.model import ModelArrays, discretize_gradient_layer


def _frame(depths):
    return pd.DataFrame({
        "Depth": depths, "Vp": [2000.0, 3000.0, 4000.0], "Vs": [1100.0, 1700.0, 2300.0],
    })


@pytest.mark.parametrize("depths", [
    [0.0, 2000.0, 1000.0], [2000.0, 1000.0, 0.0], [0.0, np.nan, 2000.0], [0.0, 1000.0, np.inf],
])
def test_depths_must_be_finite_and_in_order(depths):
    with pytest.raises(ValueError, match="Depth column"):
        ModelArrays.from_dataframe(_frame(depths))


@pytest.mark.parametrize("depths", [
    [0.0, 1000.0, 1000.0], [0.0, 1000.0, np.nextafter(1000.0, 0.0)],
])
def test_repeated_depths_are_accepted(depths):
    """Two rows with one depth give a layer without thickness, also with a rounding error."""
    np.testing.assert_array_equal(ModelArrays.from_dataframe(_frame(depths)).depths, depths)


def test_gradient_layer_ends_at_the_bottom():
    """The last thin layer is cut, and takes the velocity at the middle of what is left."""
    layers = discretize_gradient_layer(0.0, 100.0, lambda z: 1000.0 + 10.0 * z, dz=60.0)
    np.testing.assert_allclose(layers["Depth"], [0.0, 60.0])
    np.testing.assert_allclose(layers["Vp"], [1300.0, 1800.0])


def test_gradient_layer_has_no_layer_without_thickness():
    """1.0 to 1.3 m in steps of 0.1 m gives three layers, although 0.1 is not exact."""
    layers = discretize_gradient_layer(1.0, 1.3, lambda z: 2000.0 + z, dz=0.1)
    np.testing.assert_allclose(layers["Depth"], [1.0, 1.1, 1.2])


@pytest.mark.parametrize("v_func", [
    lambda z: 2000.0 if z < 50.0 else 3000.0, lambda z: 2000.0 + 10.0 * math.sqrt(z),
])
def test_gradient_layer_calls_the_function_with_one_depth(v_func):
    layers = discretize_gradient_layer(0.0, 100.0, v_func, dz=50.0)
    np.testing.assert_allclose(layers["Vp"], [v_func(25.0), v_func(75.0)])
