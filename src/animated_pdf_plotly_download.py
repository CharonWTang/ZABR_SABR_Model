"""Interactive evolution of density, option prices, and implied volatility.

Designed to fit the case format used by ``compare_model_cases``::

    cases = [
        {"model": SABR, "params": {"S0": 0.04, "T": 1.0, ...},
         "label": "SABR, nu=0.4", "n_paths": 20000, "dt": 1e-3},
        {"model": SABR, "params": {"S0": 0.04, "T": 1.0, ...},
         "label": "SABR, nu=0.8", "n_paths": 20000, "dt": 1e-3},
    ]
    prepared = prepare_pdf_evolution(cases, times=np.linspace(0.1, 1., 12))
    fig = plot_animated_pdf(prepared, html_path="sabr_pdf.html", show=True)

The implementation runs a new simulation at each requested T. That is valid
for plotting marginal distributions at each time, but can be expensive.

Requirements: numpy, plotly; scipy is used for fast Gaussian smoothing when
available, with a NumPy fallback.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go

try:
    from scipy.ndimage import gaussian_filter1d
except ImportError:
    gaussian_filter1d = None


def _as_samples(values: Any) -> np.ndarray:
    """Convert PyTorch CPU/GPU tensors or NumPy arrays into terminal samples."""
    if hasattr(values, "detach"):
        values = values.detach()
    if hasattr(values, "cpu"):
        values = values.cpu()
    arr = np.asarray(values, dtype=float).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if not len(arr):
        raise ValueError("A time snapshot has no finite Monte Carlo samples.")
    return arr


def _time_array(times: Sequence[float]) -> np.ndarray:
    arr = np.asarray(times, dtype=float)
    if arr.ndim != 1 or not len(arr) or not np.all(np.isfinite(arr)):
        raise ValueError("times must be a nonempty, finite 1D array.")
    if np.any(arr <= 0) or np.any(np.diff(arr) <= 0):
        raise ValueError("times must be strictly increasing and positive (t=0 is a Dirac mass, not a PDF).")
    return arr


def _get_times(cases: list[dict], times: Sequence[float] | None) -> np.ndarray:
    if times is not None:
        reference = _time_array(times)
    elif "times" in cases[0]:
        reference = _time_array(cases[0]["times"])
    else:
        params = cases[0].get("params", {})
        if "T" not in params:
            raise ValueError("Pass times=... explicitly (or define params['T'] in the first case).")
        maturity = float(params["T"])
        if maturity <= 0:
            raise ValueError("The maturity T must be positive.")
        reference = np.linspace(maturity / 15, maturity, 15)

    for case in cases:
        if "times" in case and not np.allclose(
            _time_array(case["times"]), reference, rtol=1e-9, atol=1e-12
        ):
            raise ValueError(f"Time grid for case {case.get('label', '?')!r} is inconsistent. "
                             "All plotted cases must use the same time grid.")
    return reference


def _simulate_snapshots(
    case: dict,
    times: np.ndarray,
    *,
    time_key: str,
    density_grid: np.ndarray | None,
    strikes: np.ndarray,
) -> tuple[
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray] | None,
    list[np.ndarray],
    list[np.ndarray],
]:
    """Rerun for each T and collect forward, alpha, price, and IV inputs."""
    from src.plot_compare import run_case

    if "model" not in case or "params" not in case:
        raise ValueError("Simulation cases need model=<class> and params=<dict>.")
    model_cls = case["model"]
    if not callable(model_cls):
        raise TypeError("case['model'] must be a model class, not a model-name string. "
                        "Results returned by the old run_case() have terminal St only; "
                        "pass the model class again to simulate additional times.")
    n_paths = int(case.get("n_paths", 20000))
    dt = float(case.get("dt", 1e-3))
    if n_paths <= 0 or dt <= 0:
        raise ValueError("n_paths and dt must be positive.")
    method = case.get("density_method", "histogram")
    if method not in ("histogram", "pricer"):
        raise ValueError("density_method must be 'histogram' or 'pricer'.")
    if method == "pricer" and density_grid is None:
        raise ValueError("density_method='pricer' requires an explicit density_grid.")
    snapshots = []
    alpha_snapshots = []
    exact_densities = [] if method == "pricer" else None
    prices = []
    vols = []
    for i, maturity in enumerate(times):
        params_t = dict(case["params"])
        params_t[time_key] = float(maturity)
        result = run_case(
            model_cls,
            params_t,
            case.get("label", model_cls.__name__),
            strikes=strikes,
            density_grid=density_grid,
            option_type=case.get("option_type", "call"),
            n_paths=n_paths,
            dt=dt,
            compute_density=(method == "pricer"),
        )
        snapshots.append(_as_samples(result["St"]))
        alpha_snapshots.append(_as_samples(result["alpha_t"]))
        prices.append(np.asarray(result["prices"], dtype=float))
        vols.append(np.asarray(result["vols"], dtype=float))
        if exact_densities is not None:
            density = np.asarray(result["density"], dtype=float)
            if not np.all(np.isfinite(density)):
                raise ValueError("pricer.f_x returned non-finite density values.")
            exact_densities.append(density)
        print(f"[{case.get('label', model_cls.__name__)}] "
              f"{i + 1}/{len(times)}: T={maturity:.4g}, n={len(snapshots[-1]):,}")
    return snapshots, alpha_snapshots, exact_densities, prices, vols


def _smooth(hist: np.ndarray, sigma_bins: float) -> np.ndarray:
    if sigma_bins <= 0:
        return hist.astype(float, copy=True)
    if gaussian_filter1d is not None:
        return gaussian_filter1d(hist.astype(float), sigma=sigma_bins, mode="constant")
    radius = max(1, int(np.ceil(4 * sigma_bins)))
    x = np.arange(-radius, radius + 1)
    kernel = np.exp(-0.5 * (x / sigma_bins) ** 2)
    kernel /= kernel.sum()
    return np.convolve(hist, kernel, mode="same")


def _auto_grid(snapshots: list[list[np.ndarray]], n_grid: int) -> np.ndarray:
    """Use robust global bounds: consistent axes for all models and frames."""
    lows = [np.quantile(x, 0.001) for case in snapshots for x in case]
    highs = [np.quantile(x, 0.999) for case in snapshots for x in case]
    lo, hi = float(min(lows)), float(max(highs))
    if np.isclose(lo, hi):
        # Degenerate distribution: allow a visible axis, even if not a PDF.
        delta = max(abs(lo) * 0.1, 1e-4)
        lo, hi = lo - delta, hi + delta
    pad = 0.08 * (hi - lo)
    return np.linspace(lo - pad, hi + pad, n_grid)


def _density_from_samples(
    samples: np.ndarray, grid: np.ndarray, sigma_bins: float, atom_at: float | None
) -> tuple[np.ndarray, float, float]:
    """Continuous histogram density, point-atom fraction and clipped tail mass.

    Density is divided by ALL Monte Carlo draws, rather than the draws inside
    the visible grid, so that tails outside the plot are not renormalized away.
    If atom_at is provided, that discrete probability mass is excluded from
    the continuous density instead of misrepresenting it as a spike in the PDF.
    """
    dx = float(grid[1] - grid[0])
    edges = np.r_[grid[0] - dx / 2, (grid[:-1] + grid[1:]) / 2, grid[-1] + dx / 2]
    all_count = len(samples)
    if atom_at is not None:
        # Numerical terminal hitting times can differ by tiny floating errors.
        tolerance = max(abs(dx) * 1e-5, 1e-7)
        atom_mask = np.isclose(samples, atom_at, rtol=0, atol=tolerance)
        atom_mass = float(np.count_nonzero(atom_mask) / all_count)
        continuous = samples[~atom_mask]
    else:
        atom_mass = 0.0
        continuous = samples
    counts, _ = np.histogram(continuous, bins=edges)
    clipped_mass = float((len(continuous) - counts.sum()) / all_count)
    density = _smooth(counts.astype(float), sigma_bins) / (all_count * dx)
    return density, atom_mass, clipped_mass


def prepare_pdf_evolution(
    cases: Sequence[Mapping[str, Any]],
    *,
    times: Sequence[float] | None = None,
    density_grid: Sequence[float] | None = None,
    n_grid: int = 450,
    smoothing_bins: float = 1.5,
    time_key: str = "T",
    strikes: Sequence[float] | None = None,
    include_analytic: bool = False,
    analytic_n_strikes: int = 200,
) -> dict[str, Any]:
    """Prepare reusable animation data from any number of cases.

    Each case must contain ``model`` and ``params``. The simulator runs once
    per requested time point, replacing ``params[T]``.

    ``strikes`` controls the common strike grid used for option prices and
    implied volatilities. If omitted, it follows ``plot_compare.py`` and uses
    ``S0 * 0.2`` through ``S0 * 1.8``.

    Optional per case:
      - density_method='pricer': evaluate MonteCarloPricer(sim).f_x(x) at
        each time, exactly as in the original run_case(); requires an explicit
        density_grid and model-based cases. Default is smoothed histogram.
      - atom_at=<float>: for absorbing SABR at F=-shift, pass atom_at=-shift
        to keep the boundary point mass out of the histogram PDF.
      - include_analytic=True: overlay the call-spline density approximation
        for gamma=1 cases. The current analytical equations do not cover other
        gamma values.
    """
    cases = [dict(c) for c in cases]
    if not cases:
        raise ValueError("Provide at least one case.")
    if n_grid < 20:
        raise ValueError("n_grid must be at least 20.")
    if smoothing_bins < 0:
        raise ValueError("smoothing_bins cannot be negative.")
    if analytic_n_strikes < 4:
        raise ValueError("analytic_n_strikes must be at least 4.")
    time_values = _get_times(cases, times)
    reference_params = cases[0].get("params", {})
    s0 = float(reference_params.get("S0", 0.04))
    if strikes is None:
        strike_values = np.arange(s0 * 0.2, s0 * 1.8, s0 * 0.05)
    else:
        strike_values = np.asarray(strikes, dtype=float)
    if (strike_values.ndim != 1 or len(strike_values) < 2
            or not np.all(np.isfinite(strike_values))
            or np.any(strike_values <= 0)
            or np.any(np.diff(strike_values) <= 0)):
        raise ValueError("strikes must be a finite, strictly increasing 1D array.")

    labels = [str(c.get("label", f"Case {i + 1}")) for i, c in enumerate(cases)]
    if len(set(labels)) != len(labels):
        raise ValueError("Each case must have a unique label for unambiguous selection.")

    if density_grid is None:
        supplied_grid = None
    else:
        supplied_grid = np.asarray(density_grid, dtype=float)
        if (supplied_grid.ndim != 1 or len(supplied_grid) < 20
                or not np.all(np.isfinite(supplied_grid))
                or not np.all(np.diff(supplied_grid) > 0)
                or not np.allclose(np.diff(supplied_grid),
                                   supplied_grid[1] - supplied_grid[0], rtol=1e-5)):
            raise ValueError("density_grid must be finite, strictly increasing and equally spaced (>=20 points).")

    snapshots: list[list[np.ndarray]] = []
    alpha_snapshots: list[list[np.ndarray]] = []
    pricer_curves: list[list[np.ndarray] | None] = []
    prices: list[list[np.ndarray]] = []
    vols: list[list[np.ndarray]] = []
    for case, label in zip(cases, labels):
        sample_series, alpha_series, pdf_series, price_series, vol_series = _simulate_snapshots(
            case,
            time_values,
            time_key=time_key,
            density_grid=supplied_grid,
            strikes=strike_values,
        )
        snapshots.append(sample_series)
        alpha_snapshots.append(alpha_series)
        pricer_curves.append(pdf_series)
        prices.append(price_series)
        vols.append(vol_series)

    grid = _auto_grid(snapshots, n_grid) if supplied_grid is None else supplied_grid
    alpha_grid = _auto_grid(alpha_snapshots, n_grid)

    densities = []
    alpha_densities = []
    atom_masses = []
    clipped_masses = []
    for case, series, external_curves in zip(cases, snapshots, pricer_curves):
        atom_at = case.get(
            "atom_at", -float(case.get("params", {}).get("shift", 0.0))
        )
        curve_series, atom_series, clip_series = [], [], []
        for i, snapshot in enumerate(series):
            hist_pdf, atom_mass, clipped_mass = _density_from_samples(
                snapshot, grid, smoothing_bins, atom_at
            )
            if external_curves is None:
                pdf = hist_pdf
            else:
                pdf = external_curves[i]
                # No post-hoc renormalization: retain the original f_x output.
                clipped_mass = max(0.0, 1.0 - float(np.trapezoid(pdf, grid)) - atom_mass)
            curve_series.append(pdf)
            atom_series.append(atom_mass)
            clip_series.append(clipped_mass)
        densities.append(np.stack(curve_series))
        atom_masses.append(np.asarray(atom_series))
        clipped_masses.append(np.asarray(clip_series))

    for series in alpha_snapshots:
        alpha_densities.append(np.stack([
            _density_from_samples(snapshot, alpha_grid, smoothing_bins, None)[0]
            for snapshot in series
        ]))

    result = {
        "labels": labels,
        "times": time_values,
        "density_grid": grid,
        "densities": np.stack(densities),  # (n_cases, n_frames, n_grid)
        "alpha_grid": alpha_grid,
        "alpha_densities": np.stack(alpha_densities),
        "atom_masses": np.stack(atom_masses),
        "clipped_masses": np.stack(clipped_masses),
        "atom_at": [
            case.get("atom_at", -float(case.get("params", {}).get("shift", 0.0)))
            for case in cases
        ],
        "strikes": strike_values,
        "prices": np.stack(prices),
        "vols": np.stack(vols),
    }
    if include_analytic:
        result = add_analytic_density_overlay(
            result, cases, analytic_n_strikes=analytic_n_strikes,
            time_key=time_key,
        )
    return result


def add_analytic_density_overlay(
    prepared: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    *,
    analytic_n_strikes: int = 200,
    time_key: str = "T",
) -> dict[str, Any]:
    """Add supported analytical density curves to existing MC animation data.

    This can be used on an already prepared distribution animation, so the
    Monte Carlo simulations do not need to be rerun. Only gamma=1 SABR/ZABR
    cases without mean reversion receive an analytic curve.
    """
    if analytic_n_strikes < 4:
        raise ValueError("analytic_n_strikes must be at least 4.")
    cases = [dict(case) for case in cases]
    labels = [str(case.get("label", f"Case {i + 1}")) for i, case in enumerate(cases)]
    if labels != list(prepared.get("labels", [])):
        raise ValueError("Case order and labels must match the prepared animation.")

    times = np.asarray(prepared["times"], dtype=float)
    grid = np.asarray(prepared["density_grid"], dtype=float)
    analytic_densities = np.full(
        (len(cases), len(times), len(grid)), np.nan, dtype=float
    )
    from src.analyticalZABR import ZABRAnalytic

    for case_index, case in enumerate(cases):
        model_name = getattr(case.get("model"), "__name__", "")
        params = case.get("params", {})
        gamma = float(params.get("gamma", 1.0))
        no_mean_reversion = (
            np.isclose(float(params.get("theta", 0.0)), 0.0)
            and np.isclose(float(params.get("kappa", 0.0)), 0.0)
        )
        if (
            model_name not in ("ZABRSim", "SABRSim")
            or not np.isclose(gamma, 1.0)
            or not no_mean_reversion
        ):
            continue
        for time_index, maturity in enumerate(times):
            params_t = dict(params)
            params_t[time_key] = float(maturity)
            analytic = ZABRAnalytic(params_t)
            analytic_grid, analytic_density = analytic.terminal_density_grid(
                n_strikes=analytic_n_strikes
            )
            analytic_densities[case_index, time_index] = np.interp(
                grid,
                analytic_grid,
                analytic_density,
                left=np.nan,
                right=np.nan,
            )

    result = dict(prepared)
    result["analytic_densities"] = analytic_densities
    return result


def plot_animated_pdf(
    prepared: Mapping[str, Any],
    *,
    title: str = "Evolution of probability density",
    html_path: str | Path | None = None,
    show: bool = True,
    frame_ms: int = 450,
) -> go.Figure:
    """Plotly animation for density, option prices, and implied volatility.

    Use the 'Cases' dropdown to show all / none / only one. Click legend
    entries to toggle ANY combination of cases. Double-click one legend entry
    to isolate it. Frame updates intentionally do not overwrite visibility.
    """
    labels = list(prepared["labels"])
    times = np.asarray(prepared["times"])
    grid = np.asarray(prepared["density_grid"])
    alpha_grid = np.asarray(prepared["alpha_grid"])
    densities = np.asarray(prepared["densities"])
    alpha_densities = np.asarray(prepared["alpha_densities"])
    atom_masses = np.asarray(prepared["atom_masses"])
    analytic_densities = prepared.get("analytic_densities")
    if analytic_densities is not None:
        analytic_densities = np.asarray(analytic_densities)
    strikes = np.asarray(prepared["strikes"])
    prices = np.asarray(prepared["prices"])
    vols = np.asarray(prepared["vols"])
    if densities.shape != (len(labels), len(times), len(grid)):
        raise ValueError("Expected densities with shape (n_cases, n_times, n_grid).")
    if alpha_densities.shape != (len(labels), len(times), len(alpha_grid)):
        raise ValueError("Expected alpha_densities with shape (n_cases, n_times, n_alpha_grid).")
    n_cases = len(labels)
    if prices.shape != (n_cases, len(times), len(strikes)):
        raise ValueError("Expected prices with shape (n_cases, n_times, n_strikes).")
    if vols.shape != prices.shape:
        raise ValueError("Expected vols to have the same shape as prices.")
    has_analytic = analytic_densities is not None
    if has_analytic and analytic_densities.shape != densities.shape:
        raise ValueError("Expected analytic_densities to match densities shape.")
    traces_per_case = 5 if has_analytic else 4
    name_of_frame = lambda t, i: f"frame_{i:04d}"
    colors = [
        "#1f77b4",  # blue
        "#d62728",  # red
        "#2ca02c",  # green
        "#9467bd",  # purple
        "#ff7f0e",  # orange
        "#17becf",  # cyan
        "#8c564b",  # brown
        "#e377c2",  # pink
    ]

    fig = go.Figure()
    case_trace_indices = []
    for j, label in enumerate(labels):
        color = colors[j % len(colors)]
        case_trace_indices.append([])
        fig.add_trace(go.Scatter(
            x=grid, y=densities[j, 0], name=label, mode="lines",
            line=dict(color=color, width=2.5),
            customdata=np.full(len(grid), atom_masses[j, 0]),
            hovertemplate=("<b>%{fullData.name}</b><br>x=%{x:.5g}"
                           "<br>density=%{y:.5g}<br>atom mass=%{customdata:.2%}"
                           "<extra></extra>"),
        ))
        case_trace_indices[-1].append(len(fig.data) - 1)
        if has_analytic:
            has_case_analytic = np.isfinite(analytic_densities[j, 0]).any()
            fig.add_trace(go.Scatter(
                x=grid, y=analytic_densities[j, 0],
                name=f"{label} analytic", legendgroup=label,
                line=dict(color=color, width=2, dash="dash"),
                mode="lines", showlegend=bool(has_case_analytic),
                hovertemplate=("<b>%{fullData.name}</b><br>S=%{x:.5g}"
                               "<br>density=%{y:.5g}<extra></extra>"),
            ))
            case_trace_indices[-1].append(len(fig.data) - 1)
        fig.add_trace(go.Scatter(
            x=alpha_grid, y=alpha_densities[j, 0], name=label, legendgroup=label,
            xaxis="x4", yaxis="y4", line=dict(color=color, width=2.5),
            showlegend=False, mode="lines",
            hovertemplate="<b>%{fullData.name}</b><br>alpha=%{x:.5g}"
                           "<br>density=%{y:.5g}<extra></extra>",
        ))
        case_trace_indices[-1].append(len(fig.data) - 1)
        fig.add_trace(go.Scatter(
            x=strikes, y=prices[j, 0], name=label, legendgroup=label,
            xaxis="x2", yaxis="y2",
            line=dict(color=color, width=2.5),
            showlegend=False, mode="lines+markers",
            hovertemplate="<b>%{fullData.name}</b><br>K=%{x:.5g}"
                           "<br>price=%{y:.5g}<extra></extra>",
        ))
        case_trace_indices[-1].append(len(fig.data) - 1)
        fig.add_trace(go.Scatter(
            x=strikes, y=vols[j, 0], name=label, legendgroup=label,
            xaxis="x3", yaxis="y3",
            line=dict(color=color, width=2.5),
            showlegend=False, mode="lines+markers",
            hovertemplate="<b>%{fullData.name}</b><br>K=%{x:.5g}"
                           "<br>IV=%{y:.5g}<extra></extra>",
        ))
        case_trace_indices[-1].append(len(fig.data) - 1)

    frames = []
    for i, t in enumerate(times):
        frame_data = []
        for j in range(n_cases):
            frame_data.append(go.Scatter(
                y=densities[j, i],
                customdata=np.full(len(grid), atom_masses[j, i]),
            ))
            if has_analytic:
                frame_data.append(go.Scatter(y=analytic_densities[j, i]))
            frame_data.extend((
                go.Scatter(y=alpha_densities[j, i]),
                go.Scatter(y=prices[j, i]),
                go.Scatter(y=vols[j, i]),
            ))
        frames.append(go.Frame(
            name=name_of_frame(t, i),
            traces=list(range(traces_per_case * n_cases)),
            data=frame_data,
        ))
    fig.frames = frames

    anim_opts = dict(frame=dict(duration=frame_ms, redraw=False),
                     transition=dict(duration=0), mode="immediate")
    play = dict(label="▶ Play", method="animate",
                args=[None, {**anim_opts, "fromcurrent": True}])
    pause = dict(label="❚❚ Pause", method="animate",
                 args=[[None], dict(frame=dict(duration=0, redraw=False),
                                    transition=dict(duration=0), mode="immediate")])
    case_buttons = [
        dict(label="Show all", method="restyle",         args=[{"visible": [True] * (traces_per_case * n_cases)}]),
        dict(label="Hide all", method="restyle", args=[{"visible": ["legendonly"] * (traces_per_case * n_cases)}]),
    ]
    for j, label in enumerate(labels):
        visibility = [False] * (traces_per_case * n_cases)
        for trace_index in case_trace_indices[j]:
            visibility[trace_index] = True
        case_buttons.append(dict(
            label=f"Only: {label}", method="restyle",
            args=[{"visible": visibility}],
        ))

    y_max = float(np.nanmax(densities))
    y_min = 0.0
    if has_analytic:
        finite_analytic = analytic_densities[np.isfinite(analytic_densities)]
        if finite_analytic.size:
            y_max = max(y_max, float(np.max(finite_analytic)))
            y_min = min(0.0, float(np.min(finite_analytic)))
    alpha_y_max = float(np.nanmax(alpha_densities))
    price_max = float(np.nanmax(prices))
    vol_min = float(np.nanmin(vols))
    vol_max = float(np.nanmax(vols))
    fig.update_layout(
        title=dict(text=title, x=0.01),
        template="plotly_white",
        height=1350,
        margin=dict(l=75, r=30, t=145, b=135),
        xaxis=dict(title="Terminal asset price Sₜ", range=[float(grid[0]), float(grid[-1])],
                   zeroline=False, domain=[0, 1]),
        yaxis=dict(title="Continuous density",
                   range=[y_min * 1.05 if y_min < 0 else 0,
                          y_max * 1.12 if y_max > 0 else 1],
                   domain=[0.78, 0.98]),
        xaxis2=dict(title="Strike", domain=[0, 1]),
        yaxis2=dict(title="Option price", range=[0, price_max * 1.12 if price_max > 0 else 1],
                    domain=[0.28, 0.48]),
        xaxis3=dict(title="Strike", domain=[0, 1]),
        yaxis3=dict(title="Implied volatility",
                    range=[max(0, vol_min * 0.95), vol_max * 1.05 if vol_max > 0 else 1],
                    domain=[0.04, 0.24]),
        xaxis4=dict(title="Terminal alpha", domain=[0, 1]),
        yaxis4=dict(title="Alpha density", range=[0, alpha_y_max * 1.12 if alpha_y_max > 0 else 1],
                    domain=[0.53, 0.73]),
        legend=dict(title="Cases: click to multi-select", x=1, y=1,
                    xanchor="right", yanchor="top", bgcolor="rgba(255,255,255,0.7)"),
        uirevision="selection",
        updatemenus=[
            dict(type="buttons", showactive=False, direction="left",
                 x=0, y=1.28, xanchor="left", yanchor="top",
                 buttons=[play, pause]),
            dict(type="dropdown", showactive=False, direction="down",
                 x=0.35, y=1.28, xanchor="left", yanchor="top",
                 buttons=case_buttons, bgcolor="white"),
        ],
        sliders=[dict(
            active=0, x=0.05, y=-0.14, len=0.90, xanchor="left", yanchor="top",
            currentvalue=dict(prefix="Time T = ", visible=True, xanchor="center"),
            pad=dict(t=55, b=10),
            steps=[dict(
                method="animate", label=f"{t:.3g}",
                args=[[name_of_frame(t, i)], dict(frame=dict(duration=0, redraw=False),
                                                  transition=dict(duration=0), mode="immediate")],
            ) for i, t in enumerate(times)],
        )],
        annotations=[dict(
            x=0, y=-0.40, xref="paper", yref="paper", showarrow=False,
            text=("Top: Monte Carlo density" + (" and analytic approximation" if has_analytic else "")
                  + "; second: alpha density; third: option price; bottom: implied volatility."),
            xanchor="left", font=dict(size=11, color="#606060"),
        )],
    )

    if html_path is not None:
        path = Path(html_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(path), include_plotlyjs=True, full_html=True,
                       auto_open=False)  # self-contained offline interactive HTML
        print(f"Saved interactive animation to {path.resolve()}")
    if show:
        fig.show()
    return fig


def animate_pdf(
    cases: Sequence[Mapping[str, Any]],
    *,
    times: Sequence[float] | None = None,
    density_grid: Sequence[float] | None = None,
    n_grid: int = 450,
    smoothing_bins: float = 1.5,
    time_key: str = "T",
    strikes: Sequence[float] | None = None,
    title: str = "Evolution of probability density",
    html_path: str | Path | None = None,
    show: bool = True,
    frame_ms: int = 450,
    include_analytic: bool = False,
    analytic_n_strikes: int = 200,
) -> go.Figure:
    """One-call convenience interface; returns the interactive Plotly Figure."""
    prepared = prepare_pdf_evolution(
        cases, times=times, density_grid=density_grid,
        n_grid=n_grid, smoothing_bins=smoothing_bins, time_key=time_key,
        strikes=strikes, include_analytic=include_analytic,
        analytic_n_strikes=analytic_n_strikes,
    )
    return plot_animated_pdf(prepared, title=title, html_path=html_path,
                             show=show, frame_ms=frame_ms)
