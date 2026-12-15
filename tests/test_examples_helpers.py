"""Smoke tests for the private examples-only helper module.

``parallelproj._examples_utils`` is not part of the public API and is excluded
from the coverage target (see ``[tool.coverage.run]`` in ``pyproject.toml`` and
``ignore`` in ``codecov.yml``).  These tests exist only to guarantee that the
module stays importable and that its main entry points run headlessly, so a
broken helper is caught in CI instead of shipping to users.

The tests run on numpy/CPU only and are deliberately not parametrized over
array backends/devices.  They create figures but never call ``show()`` (each
figure is closed immediately), so they are headless-safe and -- importantly --
do not switch the global matplotlib backend, which would make the rest of the
suite's ``fig.show()`` calls warn under a non-interactive backend.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pytest

import array_api_compat.numpy as np

from parallelproj import _examples_utils as ex


def test_module_exposes_expected_names() -> None:
    for name in (
        "suggest_array_backend_and_device",
        "elliptic_cylinder_phantom",
        "show_vol_cuts",
        "show_3d_cuts",
        "poisson_transmission_terms",
        "RadonObject",
        "RadonObjectSequence",
        "RadonDisk",
        "RadonSquare",
    ):
        assert hasattr(ex, name), f"missing {name}"

    # documented backward-compatible alias
    assert ex.show_3d_cuts is ex.show_vol_cuts


def test_suggest_array_backend_and_device_numpy() -> None:
    xp, dev = ex.suggest_array_backend_and_device("numpy", "cpu")
    assert hasattr(xp, "asarray")
    assert dev == "cpu"


def test_elliptic_cylinder_phantom_default() -> None:
    img = ex.elliptic_cylinder_phantom(np, "cpu")
    assert img.ndim == 3
    assert float(np.max(img)) > 0.0


def test_show_vol_cuts_headless() -> None:
    """Interactive viewer (forced), built headlessly."""
    vol = np.reshape(np.arange(8 * 8 * 4, dtype=np.float32), (8, 8, 4))
    fig, ax_im, widgets = ex.show_vol_cuts(vol, fig_title="smoke test", interactive=True)
    try:
        assert fig is not None
        assert ax_im is not None
        assert isinstance(widgets, dict) and len(widgets) > 0
    finally:
        plt.close(fig)


@pytest.mark.parametrize("ndim", [3, 4])
def test_show_vol_cuts_post_filter(ndim) -> None:
    """FWHM text box: filters the three spatial axes of the shown volume."""
    from scipy.ndimage import gaussian_filter

    vol = np.zeros((2, 9, 9, 7)[4 - ndim :], dtype=np.float32)
    vol[..., 4, 4, 3] = 1.0
    voxel_size = (2.0, 2.0, 4.0)
    fig, _, widgets = ex.show_vol_cuts(
        vol, voxel_size=voxel_size, interactive=True, post_filter=True
    )
    try:
        # panel 2: transaxial cut (x0, x1) at the central x2 (and first leading index)
        im = [ax for ax in fig.axes if ax.images][2].images[0]
        np.testing.assert_array_equal(np.asarray(im.get_array()), vol[..., 3].reshape(-1, 9, 9)[0].T)
        widgets["tb_fwhm"].set_val("6")
        sigma = [6.0 / (2.3548 * d) for d in voxel_size]
        ref = gaussian_filter(vol, ([0.0] if ndim == 4 else []) + sigma)
        np.testing.assert_allclose(
            np.asarray(im.get_array()), ref[..., 3].reshape(-1, 9, 9)[0].T, rtol=1e-6
        )
        widgets["tb_fwhm"].set_val("0")
        np.testing.assert_array_equal(np.asarray(im.get_array()), vol[..., 3].reshape(-1, 9, 9)[0].T)
    finally:
        plt.close(fig)


@pytest.mark.parametrize("ndim", [3, 4])
def test_show_vol_cuts_static(ndim, monkeypatch) -> None:
    """Non-interactive backend (as in the docs build): static cuts, no widgets."""
    shape = (8, 8, 4) if ndim == 3 else (3, 8, 8, 4)
    vol = np.reshape(np.arange(int(np.prod(np.asarray(shape))), dtype=np.float32), shape)
    # the default backend of the test runner can be interactive (e.g. macosx on
    # macOS, tkagg on Windows): emulate a non-interactive one for interactive=None
    monkeypatch.setattr(ex, "_interactive_backend", lambda: False)
    fig, ax_im, widgets = ex.show_vol_cuts(
        vol, voxel_size=(1.0, 1.0, 2.0), fig_title="static", origin="lower"
    )
    try:
        assert widgets == {}
        assert len(ax_im) == 3
        assert ax_im[2].get_title() == "x2 = 2"
        assert fig.get_suptitle().startswith("static")
        assert ("t = 1" in fig.get_suptitle()) == (ndim == 4)
        assert len(fig.axes) == 4  # three panels + colorbar
    finally:
        plt.close(fig)
    with pytest.raises(ValueError):
        ex.show_vol_cuts(vol, origin=("lower", "upper"), interactive=False)


def test_interactive_backend_detection(monkeypatch) -> None:
    for backend, expected in [
        ("agg", False),
        ("module://matplotlib_inline.backend_inline", False),
        ("QtAgg", True),
        ("tkagg", True),
        ("module://ipympl.backend_nbagg", True),
        ("widget", True),
    ]:
        monkeypatch.setattr(ex.plt, "get_backend", lambda b=backend: b)
        assert ex._interactive_backend() == expected, backend


def test_set_style() -> None:
    import matplotlib as mpl

    with mpl.rc_context():
        ex._reset_example_style(None, None)
        colors = mpl.rcParams["axes.prop_cycle"].by_key()["color"]
        assert tuple(colors) == ex.EXAMPLE_COLORS
        assert mpl.rcParams["legend.frameon"] is False


def test_radon_objects_construct() -> None:
    disk = ex.RadonDisk(np, "cpu", 1.0)
    seq = ex.RadonObjectSequence([disk])
    assert len(seq) == 1
    assert seq[0] is disk


def test_iterations_for_device(capsys, monkeypatch) -> None:
    """CPU: reduced number + printed note; GPU: full number, no note."""
    monkeypatch.delenv("PARALLELPROJ_EXAMPLES_FULL_ITERATIONS", raising=False)
    assert ex.iterations_for_device("cpu", cpu=3, gpu=10, what="epochs") == 3
    out = capsys.readouterr().out
    assert "NOTE" in out and "3 epochs instead of 10" in out
    assert ex.iterations_for_device("cuda", cpu=3, gpu=10) == 10
    assert ex.iterations_for_device("cuda:1", cpu=3, gpu=10) == 10
    assert capsys.readouterr().out == ""
    # no note if the CPU number is not reduced
    assert ex.iterations_for_device("cpu", cpu=10, gpu=10) == 10
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "value, expected", [("1", 10), ("true", 10), ("ON", 10), ("0", 3), ("", 3)]
)
def test_iterations_for_device_env(capsys, monkeypatch, value, expected) -> None:
    """PARALLELPROJ_EXAMPLES_FULL_ITERATIONS=1 gives the full number on the CPU."""
    monkeypatch.setenv("PARALLELPROJ_EXAMPLES_FULL_ITERATIONS", value)
    assert ex.iterations_for_device("cpu", cpu=3, gpu=10) == expected
    assert ("NOTE" in capsys.readouterr().out) == (expected == 3)
