import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import laytracer


def test_coefficient_panels_creates_expected_layout():
    angles = np.linspace(0.0, 90.0, 5)
    panels = [
        {
            "curves": [
                {
                    "y": np.linspace(0.0, 1.0, 5),
                    "label": "normalized",
                    "plot_kwargs": {"color": "tab:blue", "lw": 1.5},
                }
            ],
            "markers": [
                {
                    "angle": 30.0,
                    "label": "critical 30.0 deg",
                    "line_kwargs": {"color": "tab:red", "ls": "--", "lw": 0.8},
                }
            ],
            "title": "Panel A",
            "ylabel": r"$|T|$",
            "legend": True,
        },
        {
            "curves": [
                {
                    "y": np.linspace(1.0, 0.0, 5),
                    "plot_kwargs": {"color": "k", "lw": 1.0},
                }
            ],
            "title": "Panel B",
            "ylabel": r"$|R|$",
        },
        {
            "curves": [
                {
                    "y": np.full(5, 0.5),
                    "label": "reference",
                    "plot_kwargs": {"color": "tab:green", "lw": 1.0},
                }
            ],
            "title": "Panel C",
            "ylabel": r"$|T|$",
            "legend": True,
        },
        {
            "curves": [
                {
                    "y": np.linspace(0.2, 0.8, 5),
                    "label": "curve",
                    "plot_kwargs": {"color": "tab:orange", "lw": 1.0},
                }
            ],
            "markers": [{"angle": None}],
            "title": "Panel D",
            "ylabel": r"$|R|$",
            "legend": True,
        },
    ]

    fig, axes = laytracer.plot.coefficient_panels(
        panels,
        shape=(2, 2),
        default_x=angles,
        default_xlim=(0.0, 90.0),
        default_ylim=(-0.05, 1.05),
        default_xlabel="Incidence angle (deg)",
        suptitle="Coefficient diagnostics",
    )

    assert axes.shape == (2, 2)
    assert axes[0, 0].get_title() == "Panel A"
    assert axes[0, 0].get_ylabel() == r"$|T|$"
    assert axes[1, 1].get_xlabel() == "Incidence angle (deg)"
    assert len(axes[0, 0].lines) == 2
    assert axes[0, 0].get_legend() is not None
    assert fig._suptitle.get_text() == "Coefficient diagnostics"

    plt.close(fig)


def test_coefficient_panels_validates_panel_count():
    with pytest.raises(ValueError):
        laytracer.plot.coefficient_panels([], shape=(1, 1))


def test_coefficient_panels_styles_complex_and_evanescent_segments():
    angles = np.linspace(0.0, 40.0, 5)
    coeff = np.array([
        1.0 + 0.0j,
        0.8 + 0.0j,
        0.7 + 1e-6j,
        0.6 + 1e-6j,
        0.5 + 1e-6j,
    ])
    evanescent = np.array([False, False, False, True, True])
    panels = [
        {
            "curves": [
                {
                    "y": np.abs(coeff),
                    "complex_from": coeff,
                    "evanescent_mask": evanescent,
                    "plot_kwargs": {"color": "k", "lw": 1.0},
                }
            ],
        }
    ]

    fig, axes = laytracer.plot.coefficient_panels(
        panels,
        shape=(1, 1),
        default_x=angles,
    )

    assert len(axes[0, 0].lines) == 3
    assert axes[0, 0].lines[0].get_linestyle() == "-"
    assert axes[0, 0].lines[1].get_linestyle() == "--"
    assert axes[0, 0].lines[2].get_linestyle() == "-."
    np.testing.assert_array_equal(
        np.isnan(axes[0, 0].lines[0].get_ydata()),
        np.array([False, False, True, True, True]),
    )
    np.testing.assert_array_equal(
        np.isnan(axes[0, 0].lines[1].get_ydata()),
        np.array([True, False, False, True, True]),
    )
    np.testing.assert_array_equal(
        np.isnan(axes[0, 0].lines[2].get_ydata()),
        np.array([True, True, False, False, False]),
    )

    plt.close(fig)


def test_coefficient_panels_validates_segment_shape():
    panels = [
        {
            "curves": [
                {
                    "y": np.ones(3),
                    "complex_from": np.ones(2, dtype=complex),
                }
            ],
        }
    ]

    with pytest.raises(ValueError, match="same shape"):
        laytracer.plot.coefficient_panels(
            panels,
            shape=(1, 1),
            default_x=np.arange(3),
        )


def test_rays_2d_accepts_custom_layer_colors_and_linewidth():
    vel_df = pd.DataFrame({
        "Depth": [0.0, 1000.0],
        "Vp": [2000.0, 3000.0],
    })
    ray = np.array([[0.0, 0.0], [1000.0, 1000.0]])
    layer_colors = ["#fdc086", "#ffff99"]

    fig, ax = plt.subplots()
    laytracer.plot.rays_2d(
        vel_df,
        rays=[ray],
        ax=ax,
        xlim=(0.0, 1000.0),
        ylim=(1200.0, 0.0),
        discrete_colorbar=True,
        layer_colors=layer_colors,
        ray_linewidth=2.2,
    )

    facecolors = ax.collections[0].get_facecolors()
    expected = np.array([matplotlib.colors.to_rgba(color) for color in layer_colors])
    np.testing.assert_allclose(facecolors[:2], expected)
    assert ax.lines[0].get_linewidth() == 2.2

    plt.close(fig)


def test_rays_2d_adds_colorbar_without_module_name_error():
    vel_df = pd.DataFrame({
        "Depth": [0.0, 1000.0],
        "Vp": [2000.0, 3000.0],
    })
    ray = np.array([[0.0, 0.0], [1000.0, 1000.0]])

    fig, ax = plt.subplots()
    laytracer.plot.rays_2d(
        vel_df,
        rays=[ray],
        ax=ax,
        xlim=(0.0, 1000.0),
        ylim=(1200.0, 0.0),
        add_colorbar=True,
    )

    assert len(fig.axes) == 2
    plt.close(fig)


def test_rays_2d_uses_ray_extent_without_x_padding():
    vel_df = pd.DataFrame({
        "Depth": [0.0, 1000.0],
        "Vp": [2000.0, 3000.0],
    })
    ray = np.array([[0.0, 0.0], [1000.0, 1000.0]])

    fig, ax = plt.subplots()
    laytracer.plot.rays_2d(
        vel_df,
        rays=[ray],
        ax=ax,
        ylim=(1200.0, 0.0),
    )

    assert ax.get_xlim() == (0.0, 1000.0)

    plt.close(fig)


def test_velocity_profile_draws_the_gradient_of_each_layer():
    vel_df = pd.DataFrame({
        "Depth": [0.0, 1000.0],
        "Vp": [2000.0, 3000.0],
        "dVp_dz": [0.5, 0.0],
    })

    fig, ax = plt.subplots()
    laytracer.plot.velocity_profile(vel_df, param="Vp", ax=ax)

    velocities, depths = ax.lines[0].get_data()
    np.testing.assert_allclose(depths[:2], [0.0, 1000.0])
    np.testing.assert_allclose(velocities[:4], [2000.0, 2500.0, 3000.0, 3000.0])

    plt.close(fig)


def test_rays_2d_draws_gradient_layers_as_bands():
    vel_df = pd.DataFrame({
        "Depth": [0.0, 1000.0],
        "Vp": [2000.0, 3000.0],
        "dVp_dz": [0.5, 0.0],
    })
    ray = np.array([[0.0, 0.0], [1000.0, 1000.0]])

    fig, ax = plt.subplots()
    laytracer.plot.rays_2d(vel_df, rays=[ray], ax=ax, ylim=(1200.0, 0.0), add_colorbar=True)

    mesh = ax.collections[0]
    velocities = np.asarray(mesh.get_array()).ravel()
    assert velocities.size == laytracer.plot._GRADIENT_BANDS + 1
    assert np.all(np.diff(velocities[:-1]) > 0.0)
    assert 2000.0 < velocities[0] < velocities[-2] < 2500.0
    assert velocities[-1] == 3000.0

    plt.close(fig)


def test_rays_2d_draws_dipping_layers():
    vel_df = pd.DataFrame({"Depth": [0.0, 500.0, 1100.0], "Vp": [2000.0, 3500.0, 4500.0]})
    dip = laytracer.LayerDip(20.0, 0.0, (100.0, 0.0))
    ray = np.array([[-1000.0, 0.0, 0.0], [1000.0, 0.0, 600.0], [3000.0, 0.0, 0.0]])

    fig, ax = plt.subplots()
    laytracer.plot.rays_2d(vel_df, rays=[ray], ax=ax, dip=dip)

    corners = ax.collections[0].get_coordinates()
    slope = np.tan(np.radians(20.0))
    for row, depth in ((1, 500.0), (2, 1100.0)):
        (x_lo, z_lo), (x_hi, z_hi) = corners[row]
        assert (x_lo, x_hi) == (-1000.0, 3000.0)
        assert z_lo == pytest.approx(depth + slope * (x_lo - 100.0))
        assert z_hi == pytest.approx(depth + slope * (x_hi - 100.0))
    # The first and the last layer fill the view at both ends of the section.
    bottom, top = ax.get_ylim()
    assert top == 0.0 and bottom == pytest.approx(1.1 * (1100.0 + slope * 2900.0))
    assert np.all(corners[0][:, 1] <= top) and np.all(corners[-1][:, 1] >= bottom)

    plt.close(fig)


def test_rays_2d_draws_the_interfaces_of_dipping_gradient_layers():
    vel_df = pd.DataFrame({
        "Depth": [0.0, 1000.0],
        "Vp": [2000.0, 3000.0],
        "dVp_dz": [0.5, 0.0],
    })
    dip = laytracer.LayerDip(10.0, 180.0)
    ray = np.array([[0.0, 0.0], [1000.0, 800.0]])

    fig, ax = plt.subplots()
    laytracer.plot.rays_2d(vel_df, rays=[ray], ax=ax, dip=dip)

    (x0, z0), (x1, z1) = ax.collections[1].get_segments()[0]
    assert z0 == pytest.approx(1000.0) and x0 == 0.0
    assert (z1 - z0) / (x1 - x0) == pytest.approx(-np.tan(np.radians(10.0)))

    plt.close(fig)


def test_rays_3d_draws_dipping_interfaces_as_planes():
    vel_df = pd.DataFrame({"Depth": [0.0, 500.0, 1100.0], "Vp": [2000.0, 3500.0, 4500.0]})
    dip = laytracer.LayerDip(20.0, 30.0, (10.0, -20.0))
    ray = np.array([[0.0, 0.0, 0.0], [800.0, 300.0, 400.0], [1600.0, 600.0, 0.0]])

    figure = laytracer.plot.rays_3d(vel_df, rays=[ray], dip=dip)
    surfaces = [trace for trace in figure.data if trace.type == "surface"]
    assert len(surfaces) == 2
    for surface, depth in zip(surfaces, (500.0, 1100.0)):
        x, y, z = (np.asarray(values) for values in (surface.x, surface.y, surface.z))
        assert x.min() < 0.0 and x.max() > 1600.0 and y.min() < 0.0 and y.max() > 600.0
        np.testing.assert_allclose(z, dip.vertical_depth(depth, x, y))

    flat = laytracer.plot.rays_3d(vel_df, rays=[ray])
    assert not any(trace.type == "surface" for trace in flat.data)


def test_rays_2d_skips_empty_rays():
    """A head wave that does not exist has an empty ray path."""
    vel_df = pd.DataFrame({
        "Depth": [0.0, 1000.0],
        "Vp": [2000.0, 3000.0],
    })
    ray = np.array([[0.0, 0.0, 0.0], [1000.0, 0.0, 1000.0]])
    empty = np.empty((0, 3))

    for rays, n_lines in (([empty, ray], 1), ([empty], 0)):
        fig, ax = plt.subplots()
        laytracer.plot.rays_2d(vel_df, rays=rays, ax=ax)
        assert len(ax.lines) == n_lines
        plt.close(fig)


def test_rays_2d_shows_what_lies_above_depth_zero():
    """The default depth axis starts at 0, or higher if the model or the data do."""
    model = pd.DataFrame({
        "Depth": [0.0, 1000.0], "Vp": [2000.0, 3000.0], "Vs": [1100.0, 1700.0],
    })
    ray = np.array([[0.0, 0.0, 100.0], [500.0, 0.0, 900.0]])
    for frame, rays, receivers, top in (
        (model, [ray], None, 0.0),
        (model.assign(Depth=[-500.0, 1000.0]), [ray], None, -500.0),
        (model, [ray - [0.0, 0.0, 300.0]], None, -200.0),
        (model, [ray], [500.0, 0.0, -250.0], -250.0),
    ):
        axis = laytracer.plot.rays_2d(frame, rays, receivers=receivers)
        assert axis.get_ylim() == pytest.approx((1100.0, top))
        plt.close(axis.figure)
