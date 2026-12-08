"""Fim_plot: the interval read from profile points, the parameter order, the weakest directions, and a figure that gets written."""
import json
import os

import numpy as np
import pytest

from pyantigen.engine import Fim_plot as FP

pytest.importorskip("matplotlib")


def _quad(mle, curv, xs):
    return [(x, 0.5 * curv * (x - mle) ** 2, True) for x in xs]


def test_a_crossed_side_is_interpolated_at_the_cut_and_an_open_side_ends_at_its_last_point():
    pts = _quad(1.0, 2.0, [0.0, 0.5, 1.5, 2.0, 3.0])                # dnll = (x - 1)^2
    ext = FP.profile_extent(pts, 1.0, thr=1.9207)
    assert ext["high"][1] == "closed" and abs(ext["high"][0] - (2.0 + (1.9207 - 1.0) / (4.0 - 1.0))) < 1e-9     # between 2.0 and 3.0
    assert ext["low"] == (0.0, "open")                                # 0.0 is at dnll 1.0: never over the cut
    short = [q for q in pts if q[0] <= 1.5]
    assert FP.profile_extent(short, 1.0)["high"] == (1.5, "open")


def test_a_crossing_set_by_an_unconverged_point_is_a_bound_and_a_side_without_points_is_open_with_no_extent():
    pts = [(1.5, 0.3, True), (2.0, 5.0, False)]                  # over the cut but not converged: dnll is only an upper bound
    ext = FP.profile_extent(pts, 1.0)
    assert ext["high"][1] == "bound" and abs(ext["high"][0] - (1.5 + (1.9207 - 0.3) / (5.0 - 0.3) * 0.5)) < 1e-9
    assert ext["low"] == (None, "open")


def test_cluster_order_is_a_permutation_that_keeps_correlated_parameters_together():
    corr = np.eye(5)
    corr[0, 3] = corr[3, 0] = 0.95
    corr[1, 4] = corr[4, 1] = -0.9
    order = FP.cluster_order(corr)
    assert sorted(order) == list(range(5))
    pos = {p: i for i, p in enumerate(order)}
    assert abs(pos[0] - pos[3]) == 1 and abs(pos[1] - pos[4]) == 1


def test_weakest_directions_are_the_smallest_eigenvalues_with_a_positive_largest_loading():
    F = np.diag([100.0, 1.0, 10.0])
    F[0, 1] = F[1, 0] = 0.5
    lam, V = FP.weakest_directions(F, k=2)
    assert lam[0] < lam[1] < 10.0 + 1e-6 and V.shape == (2, 3)
    assert all(v[int(np.argmax(np.abs(v)))] > 0 for v in V) and np.allclose(np.linalg.norm(V, axis=1), 1.0)


def _fixture(tmp_path):
    names, scales, x = ["a", "b", "c"], ["log10", "log10", "lin"], np.array([0.0, 1.0, 2.0])
    F = np.array([[50.0, 40.0, 0.0], [40.0, 50.0, 0.0], [0.0, 0.0, 9.0]])
    pdir = tmp_path / "SILK" / "profiles" / "run" / "amici"
    (pdir / "fim").mkdir(parents=True)
    np.savez(pdir / "fim" / "fim.npz", names=names, scales=scales, x=x, F=F)
    for k, n in enumerate(names):
        pts = _quad(x[k], 8.0 if n != "c" else 2.0, [x[k] + d for d in (-1.0, -0.5, -0.2, 0.2, 0.5, 1.0)])
        with open(pdir / f"profile_{k}_up.jsonl", "w") as fh:
            for xx, d, _c in pts:
                fh.write(json.dumps({"param": n, "x_fixed": xx, "nll": d, "dnll": d, "evals": 5, "verdict": "converged"}) + "\n")
    return pdir, names, scales, x, F


def test_the_figure_is_written_with_and_without_profile_points(tmp_path):
    pdir, names, scales, x, F = _fixture(tmp_path)
    out = FP.draw(str(tmp_path / "a.png"), "t", names, scales, x, F, {n: [(1.0, 0.0, True)] for n in names})
    bare = FP.draw(str(tmp_path / "b.png"), "t", names, scales, x, F, None)
    assert os.path.getsize(out) > 5000 and os.path.getsize(bare) > 5000


def test_the_program_reads_the_folders_and_names_the_file(tmp_path, capsys):
    pdir, *_ = _fixture(tmp_path)
    assert FP.main([str(pdir), "--no-timestamp"]) == 0
    assert (tmp_path / "SILK" / "SILK_run_fim.png").stat().st_size > 5000
    with pytest.raises(SystemExit):
        FP.main([str(tmp_path)])                                  # no fim.npz there


def test_the_stage_figure_is_named_like_the_profile_plots_and_never_stops_the_stage(tmp_path):
    pdir, names, scales, x, F = _fixture(tmp_path)
    results = tmp_path / "results"
    logs = []
    out = FP.save_for_stage(str(pdir), str(results), "Model", "Tag", log=logs.append)
    assert os.path.basename(out).startswith("Model_Tag_fim_") and out.endswith(".png") and os.path.getsize(out) > 5000
    assert os.path.dirname(out) == str(results)
    missing = FP.save_for_stage(str(tmp_path / "nothing"), str(results), "Model", "Tag", log=logs.append)
    assert missing is None and any("does not exist" in m for m in logs)


def _capture_figure(monkeypatch):
    """The figure draw() makes, kept open so its geometry can be read (draw() closes it before returning)."""
    import matplotlib.pyplot as plt
    kept = []
    real_close = plt.close
    monkeypatch.setattr(plt, "close", lambda fig=None: kept.append(fig) if fig is not None and not kept else None)
    return kept, real_close


def test_the_title_of_panel_c_does_not_cover_the_last_row_of_panel_b(tmp_path, monkeypatch):
    """With few parameters the figure is short; a fixed small gap between the panels used to put C's title over B's last row."""
    kept, real_close = _capture_figure(monkeypatch)
    names, scales = ["a", "b", "c", "d"], ["log10"] * 4
    F = np.diag([50.0, 40.0, 30.0, 20.0]) + 5.0
    FP.draw(str(tmp_path / "f.png"), "t", names, scales, np.zeros(4), F, None)
    fig = kept[0]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axB, axC = [a for a in fig.axes if a.get_title(loc="left").startswith(("B", "C"))]
    title_c = axC._left_title.get_window_extent(renderer)
    assert title_c.y1 <= axB.get_window_extent(renderer).y0 + 0.5        # C's title lies wholly below panel B
    real_close(fig)


def test_the_colorbar_sits_next_to_panel_b_not_half_a_panel_away(tmp_path, monkeypatch):
    kept, real_close = _capture_figure(monkeypatch)
    names, scales = ["a", "b", "c"], ["lin"] * 3
    FP.draw(str(tmp_path / "f.png"), "t", names, scales, np.zeros(3), np.diag([50.0, 40.0, 30.0]) + 5.0, None)
    fig = kept[0]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axB = next(a for a in fig.axes if a.get_title(loc="left").startswith("B"))
    cbar = axB.child_axes[0]                                 # an inset axes: not in fig.axes
    gap = cbar.get_window_extent(renderer).x0 - axB.get_window_extent(renderer).x1
    assert gap < 0.35 * axB.get_window_extent(renderer).width
    real_close(fig)


def test_a_singular_information_matrix_draws_without_huge_correlation_labels(tmp_path, monkeypatch):
    """A parameter with no information: its correlations are blank, not 1e281 printed with 280 digits."""
    kept, real_close = _capture_figure(monkeypatch)
    names, scales = ["a", "b", "dead"], ["lin"] * 3
    rng = np.random.default_rng(4)
    J = np.column_stack([rng.normal(size=20) * 7, rng.normal(size=20) * 6, 1e-17 * rng.normal(size=20)])
    F = J.T @ J                                                  # the third column is rounding noise, like AMICI's zero sensitivity
    FP.draw(str(tmp_path / "f.png"), "t", names, scales, np.zeros(3), F, None)
    fig = kept[0]
    fig.canvas.draw()
    texts = [t.get_text() for ax in fig.axes for t in ax.texts]
    assert all(len(t) < 20 for t in texts), [t[:30] for t in texts if len(t) >= 20]
    real_close(fig)
