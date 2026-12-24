import numpy as np
import matplotlib.pyplot as plt


def trapezoid_integral(y, x):
    """Integrate with the NumPy API available in the current environment."""
    integrator = getattr(np, "trapezoid", None)
    if integrator is None:
        integrator = np.trapz
    return integrator(y, x)


def _analytic_supported(params, model_name):
    if model_name not in ("ZABRSim", "SABRSim"):
        return False
    return (
        np.isclose(float(params.get("gamma", 1.0)), 1.0)
        and np.isclose(float(params.get("theta", 0.0)), 0.0)
        and np.isclose(float(params.get("kappa", 0.0)), 0.0)
    )


def _analytic_otm_payoffs(params, strikes, n_strikes=250):
    from src.analyticalZABR import ZABRAnalytic

    analytic = ZABRAnalytic(params)
    strikes = np.asarray(strikes, dtype=float).reshape(-1)
    analytic.solve_spline_system(n_strikes=n_strikes)

    otm_prices = []
    for strike in strikes:
        try:
            price = float(analytic.otm_price(strike))
        except (ValueError, np.linalg.LinAlgError, RuntimeError):
            otm_prices.append(np.nan)
            continue
        otm_prices.append(price)

    return np.asarray(otm_prices, dtype=float)


def run_case(
    model_cls,
    params,
    label,
    strikes=None,
    density_grid=None,
    option_type='call',
    n_paths=50000,
    dt=1e-4,
    compute_density=True,
):
    """Run one simulation and return the implied vol, price, and density data."""
    from src.simulator import MonteCarloPricer

    sim = model_cls(params)
    sim.run(dt=dt, n_paths=n_paths)
    print(f"Simulation completed for {label} with {n_paths} paths and dt={dt}.")
    print(f"Absorption rate: {sim.absorption_rate}")
    pricer = MonteCarloPricer(sim)

    S0 = params.get('S0', 0.04)

    if strikes is None:
        strikes = np.arange(S0 * 0.2, S0 * 1.8, S0 * 0.05)
    strikes = np.asarray(strikes, dtype=float)

    prices = np.array([pricer.payoffs(float(k)) for k in strikes])
    vols = np.array([pricer.implied_vol(float(k)) for k in strikes])

    shift = params.get('shift', 0.0)
    if compute_density:
        if density_grid is None:
            density_grid = np.arange(-shift, S0 * 2.0, 0.0001)
        density_grid = np.asarray(density_grid, dtype=float)
        density = np.array([pricer.f_x(float(x)) for x in density_grid])
    else:
        density_grid = None
        density = None

    St = sim.St.cpu().numpy() if hasattr(sim.St, 'cpu') else np.asarray(sim.St)
    alpha_t = sim.alpha_t.cpu().numpy() if hasattr(sim.alpha_t, 'cpu') else np.asarray(sim.alpha_t)

    return {
        'label': label,
        'model': model_cls.__name__,
        'params': params,
        'strikes': strikes,
        'vols': vols,
        'prices': prices,
        'density_grid': density_grid,
        'density': density,
        'St': St,
        'alpha_t': alpha_t,
        'absorption_rate': sim.absorption_rate,
    }


def prepare_case_results(cases):
    """cases: list of dicts with keys: model, params, label, optional strikes, density_grid, n_paths, dt, option_type"""
    results = []
    for case in cases:
        results.append(
            run_case(
                case['model'],
                case['params'],
                case['label'],
                strikes=case.get('strikes'),
                density_grid=case.get('density_grid'),
                option_type=case.get('option_type', 'call'),
                n_paths=case.get('n_paths', 50000),
                dt=case.get('dt', 1e-4),
                compute_density=case.get('compute_density', True),
            )
        )
    return results


def as_results(data):
    """Accept either original cases or precomputed results, without rerunning simulation."""
    if not data:
        return []
    if isinstance(data, dict):
        return [data]
    if all(isinstance(item, dict) and 'St' in item for item in data):
        return list(data)
    return prepare_case_results(data)


def compare_implied_vols(results_or_cases, title='Model Comparison', figsize=(10, 5)):
    results = as_results(results_or_cases)

    plt.figure(figsize=figsize)
    for item in results:
        plt.plot(item['strikes'], item['vols'], marker='o', label=item['label'])

        params = item.get('params', {})
        if _analytic_supported(params, item.get('model', '')):
            from src.analyticalZABR import ZABRAnalytic

            analytic = ZABRAnalytic(params)
            analytic.solve_spline_system(n_strikes=250)
            analytic_vols = []
            for strike in item['strikes']:
                try:
                    analytic_vols.append(float(analytic.implied_vol(float(strike))))
                except (ValueError, np.linalg.LinAlgError, RuntimeError):
                    analytic_vols.append(np.nan)
            analytic_vols = np.asarray(analytic_vols, dtype=float)
            finite = np.isfinite(analytic_vols)
            if np.any(finite):
                plt.plot(
                    np.asarray(item['strikes'])[finite],
                    analytic_vols[finite],
                    linestyle='--',
                    linewidth=2.0,
                    label=f"{item['label']} (analytic)",
                )

    plt.xlabel('Strikes')
    plt.ylabel('Implied Volatility')
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.show()


def compare_terminal_density(
    results_or_cases,
    title='Terminal Density Comparison',
    figsize=(10, 5),
    bins=80,
    show_analytic=False,
    analytic_n_strikes=200,
):
    """Compare terminal densities, optionally overlaying the gamma=1 analytic curve.

    The analytic solver currently supports the SABR boundary case gamma=1.
    In analytic mode the Monte Carlo curve is estimated from the continuous
    samples, while absorbed paths are shown separately as point masses.
    """
    if bins < 2:
        raise ValueError("bins must be at least 2")

    # Analytic mode needs terminal samples but does not need run_case's costly
    # point-by-point KDE. Keep already prepared results untouched.
    precomputed = (
        isinstance(results_or_cases, dict) and 'St' in results_or_cases
    ) or (
        not isinstance(results_or_cases, dict)
        and bool(results_or_cases)
        and all(isinstance(item, dict) and 'St' in item for item in results_or_cases)
    )
    if show_analytic and not precomputed:
        cases = [results_or_cases] if isinstance(results_or_cases, dict) else list(results_or_cases)
        cases = [dict(case, compute_density=False) for case in cases]
        results = prepare_case_results(cases)
    else:
        results = as_results(results_or_cases)

    plt.figure(figsize=figsize)
    if show_analytic:
        from src.analyticalZABR import ZABRAnalytic

        samples_by_item = [
            np.asarray(item['St'], dtype=float).reshape(-1)
            for item in results
            if item.get('St') is not None
        ]
        if not samples_by_item:
            raise ValueError("Analytic comparison requires terminal Monte Carlo samples.")

        lower = min(float(np.quantile(samples, 0.001)) for samples in samples_by_item)
        upper = max(float(np.quantile(samples, 0.999)) for samples in samples_by_item)
        boundaries = [
            -float(item.get('params', {}).get('shift', 0.0))
            for item in results
            if item.get('St') is not None
        ]
        lower = min(lower, min(boundaries))
        upper = max(upper, max(boundaries))
        if np.isclose(lower, upper):
            pad = max(abs(lower) * 0.1, 1e-6)
        else:
            pad = 0.04 * (upper - lower)
        edges = np.linspace(lower - pad, upper + pad, bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        widths = np.diff(edges)
        unsupported = []

        for item in results:
            St = item.get('St')
            if St is None:
                continue
            St = np.asarray(St, dtype=float).reshape(-1)
            params = item.get('params', {})
            shift = float(params.get('shift', 0.0))
            atom_at = -shift
            atom_tolerance = max(float(widths[0]) * 1e-5, 1e-7)
            atom_mask = np.isclose(St, atom_at, rtol=0, atol=atom_tolerance)
            continuous = St[~atom_mask]
            counts, _ = np.histogram(continuous, bins=edges)
            # Divide by all paths so the continuous curve integrates to its
            # probability mass instead of being renormalized after absorption.
            mc_density = counts / (len(St) * widths)
            (line,) = plt.plot(
                centers, mc_density, linewidth=1.8,
                label=f"{item['label']} (MC continuous)",
            )
            atom_mass = float(atom_mask.mean())
            if atom_mass > 0:
                plt.axvline(
                    atom_at, color=line.get_color(), linestyle=':', alpha=0.75,
                    label=f"{item['label']} atom: {atom_mass:.2%}",
                )

            gamma = float(params.get('gamma', 1.0))
            model_name = item.get('model', '')
            no_mean_reversion = (
                np.isclose(float(params.get('theta', 0.0)), 0.0)
                and np.isclose(float(params.get('kappa', 0.0)), 0.0)
            )
            if (
                model_name in ('ZABRSim', 'SABRSim')
                and np.isclose(gamma, 1.0)
                and no_mean_reversion
            ):
                analytic = ZABRAnalytic(params)
                analytic_grid, analytic_density = analytic.terminal_density_grid(
                    n_strikes=analytic_n_strikes,
                )
                plt.plot(
                    analytic_grid, analytic_density, linestyle='--', linewidth=2.2,
                    color=line.get_color(),
                    label=f"{item['label']} (analytic approximation)",
                )
            else:
                unsupported.append(f"{item['label']} (model={model_name}, gamma={gamma:g})")

        if unsupported:
            print(
                "Analytic curve skipped for " + ", ".join(unsupported)
                + "; the current analytical equations support gamma=1 only."
            )
    else:
        for item in results:
            if 'density' in item and item.get('density_grid') is not None:
                plt.plot(item['density_grid'], item['density'], label=item['label'])
            else:
                St = item.get('St')
                if St is not None:
                    hist, edges = np.histogram(St, bins=bins, density=True)
                    centers = 0.5 * (edges[:-1] + edges[1:])
                    plt.plot(centers, hist, label=item['label'])

    plt.xlabel('Terminal Asset Price $S_T$')
    plt.ylabel('Density')
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.show()


def plot_mc_vs_analytic_density(
    samples,
    analytic_grid,
    analytic_density,
    params,
    *,
    bins=150,
    figsize=(10, 5.5),
    title=None,
    analytic_label="Analytical approximation",
    show=True,
):
    """Plot a Monte Carlo terminal distribution against an analytic density.

    Absorbed paths at ``S=-shift`` are excluded from the continuous histogram
    and reported as a point mass. The histogram is normalized by all finite
    Monte Carlo samples, preserving its continuous probability mass.

    Returns ``(figure, axis, diagnostics)`` for further notebook use.
    """
    if bins < 2:
        raise ValueError("bins must be at least 2")

    samples = np.asarray(samples, dtype=float).reshape(-1)
    samples = samples[np.isfinite(samples)]
    if len(samples) < 2:
        raise ValueError("At least two finite Monte Carlo samples are required.")

    analytic_grid = np.asarray(analytic_grid, dtype=float).reshape(-1)
    analytic_density = np.asarray(analytic_density, dtype=float).reshape(-1)
    if len(analytic_grid) != len(analytic_density) or len(analytic_grid) < 2:
        raise ValueError("analytic_grid and analytic_density must have equal length >= 2.")
    if not np.all(np.isfinite(analytic_grid)) or not np.all(np.isfinite(analytic_density)):
        raise ValueError("The analytical grid and density must contain only finite values.")
    if not np.all(np.diff(analytic_grid) > 0):
        raise ValueError("analytic_grid must be strictly increasing.")

    shift = float(params.get("shift", 0.0))
    boundary = -shift
    lower = min(float(np.quantile(samples, 0.001)), float(analytic_grid[0]), boundary)
    upper = max(float(np.quantile(samples, 0.999)), float(analytic_grid[-1]), boundary)
    if np.isclose(lower, upper):
        padding = max(abs(lower) * 0.1, 1e-6)
    else:
        padding = 0.04 * (upper - lower)
    edges = np.linspace(lower - padding, upper + padding, bins + 1)
    widths = np.diff(edges)

    atom_tolerance = max(float(widths[0]) * 1e-5, 1e-7)
    atom_mask = np.isclose(samples, boundary, rtol=0.0, atol=atom_tolerance)
    atom_mass = float(atom_mask.mean())
    counts, _ = np.histogram(samples[~atom_mask], bins=edges)
    mc_density = counts / (len(samples) * widths)

    fig, ax = plt.subplots(figsize=figsize)
    ax.stairs(mc_density, edges, label="Monte Carlo (continuous part)", linewidth=1.8)
    ax.plot(
        analytic_grid,
        analytic_density,
        "--",
        linewidth=2.2,
        label=analytic_label,
    )
    if atom_mass > 0:
        ax.axvline(
            boundary,
            color="black",
            linestyle=":",
            label=f"MC boundary atom: {atom_mass:.2%}",
        )
    ax.set_xlabel(r"Terminal asset price $S_T$")
    ax.set_ylabel("Probability density")
    if title is None:
        title = f"SABR terminal distribution, T={float(params.get('T', 0.0)):g}"
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()

    diagnostics = {
        "mc_continuous_mass_in_displayed_range": float(np.sum(mc_density * widths)),
        "mc_boundary_atom": atom_mass,
        "analytic_continuous_mass_on_grid": float(
            trapezoid_integral(analytic_density, analytic_grid)
        ),
        "analytic_min_density": float(np.min(analytic_density)),
    }
    if show:
        plt.show()
    return fig, ax, diagnostics


def plot_sabr_distribution(
    params,
    *,
    source="analytical",
    n_strikes=250,
    n_paths=50000,
    dt=1e-3,
    bins=150,
    seed=2026,
    figsize=(10, 5.5),
    show=True,
):
    """Plot one SABR terminal distribution from either analytical or MC output.

    Set ``source='analytical'`` for the call-price-spline approximation or
    ``source='simulator'`` for a Monte Carlo histogram. Only one source is
    plotted per call; the returned diagnostics summarize its mass.
    """
    if source not in ("analytical", "simulator"):
        raise ValueError("source must be 'analytical' or 'simulator'.")

    shift = float(params.get("shift", 0.0))
    boundary = -shift
    fig, ax = plt.subplots(figsize=figsize)

    if source == "analytical":
        from src.analyticalZABR import ZABRAnalytic

        analytic = ZABRAnalytic(params)
        asset_grid, density = analytic.terminal_density_grid(n_strikes=n_strikes)
        continuous_mass = float(trapezoid_integral(density, asset_grid))
        diagnostics = {
            "source": source,
            "continuous_mass_on_grid": continuous_mass,
            "minimum_density": float(np.min(density)),
        }
        ax.plot(asset_grid, density, linewidth=2.2, label="Analytical approximation")
    else:
        if n_paths < 2 or dt <= 0 or bins < 2:
            raise ValueError("Require n_paths >= 2, dt > 0, and bins >= 2.")
        import torch
        from src.simulator import SABRSim

        torch.manual_seed(seed)
        sim = SABRSim(params)
        terminal = sim.run(dt=dt, n_paths=n_paths)
        if hasattr(terminal, "detach"):
            terminal = terminal.detach()
        if hasattr(terminal, "cpu"):
            terminal = terminal.cpu()
        samples = np.asarray(terminal, dtype=float).reshape(-1)
        samples = samples[np.isfinite(samples)]
        if len(samples) < 2:
            raise ValueError("The simulator returned fewer than two finite samples.")

        atom_tolerance = 1e-7
        atom_mask = np.isclose(samples, boundary, rtol=0.0, atol=atom_tolerance)
        atom_mass = float(atom_mask.mean())
        lower = min(float(np.quantile(samples, 0.001)), boundary)
        upper = float(np.quantile(samples, 0.999))
        if np.isclose(lower, upper):
            padding = max(abs(lower) * 0.1, 1e-6)
        else:
            padding = 0.04 * (upper - lower)
        edges = np.linspace(lower - padding, upper + padding, bins + 1)
        widths = np.diff(edges)
        counts, _ = np.histogram(samples[~atom_mask], bins=edges)
        density = counts / (len(samples) * widths)
        ax.stairs(density, edges, label="Monte Carlo (continuous part)", linewidth=1.8)
        if atom_mass > 0:
            ax.axvline(
                boundary,
                color="black",
                linestyle=":",
                label=f"Boundary atom: {atom_mass:.2%}",
            )
        diagnostics = {
            "source": source,
            "continuous_mass_in_displayed_range": float(np.sum(density * widths)),
            "boundary_atom": atom_mass,
            "simulator_absorption_rate": float(sim.absorption_rate),
            "n_paths": int(len(samples)),
            "dt": float(dt),
        }

    ax.set_xlabel(r"Terminal asset price $S_T$")
    ax.set_ylabel("Probability density")
    ax.set_title(f"SABR terminal distribution, T={float(params['T']):g} ({source})")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    if show:
        plt.show()
    return fig, ax, diagnostics


def _gaussian_kde(samples, grid, bandwidth_scale=1.0):
    """Evaluate a Gaussian KDE without requiring scipy."""
    samples = np.asarray(samples, dtype=float).reshape(-1)
    grid = np.asarray(grid, dtype=float).reshape(-1)
    n = len(samples)
    if n < 2:
        raise ValueError("At least two samples are required to estimate a density.")

    std = float(np.std(samples, ddof=1))
    iqr = float(np.subtract(*np.percentile(samples, [75, 25])))
    robust_std = min(std, iqr / 1.34) if iqr > 0 else std
    scale = robust_std if robust_std > 0 else max(abs(float(samples.mean())), 1.0)
    bandwidth = 0.9 * scale * n ** (-1.0 / 5.0) * bandwidth_scale
    bandwidth = max(float(bandwidth), np.finfo(float).eps)

    density = np.zeros_like(grid)
    normalization = n * bandwidth * np.sqrt(2.0 * np.pi)
    # Process chunks to avoid allocating an unnecessarily large matrix.
    for start in range(0, n, 4096):
        chunk = samples[start:start + 4096]
        z = (grid[:, None] - chunk[None, :]) / bandwidth
        density += np.exp(-0.5 * z * z).sum(axis=1)
    return density / normalization


def compare_terminal_alpha_density(
    results_or_cases,
    title='Terminal Alpha Distribution Comparison',
    figsize=(10, 5),
    bins=250,
    grid=None,
    bandwidth_scale=1.0,
):
    """Compare smooth KDE estimates of terminal volatility-factor densities."""
    results = as_results(results_or_cases)
    if bandwidth_scale <= 0:
        raise ValueError("bandwidth_scale must be positive.")
    alpha_samples = [
        np.asarray(item['alpha_t'], dtype=float).reshape(-1)
        for item in results
        if item.get('alpha_t') is not None
    ]
    if not alpha_samples:
        raise ValueError("No terminal alpha samples found. Run the simulator first.")

    finite_samples = [samples[np.isfinite(samples)] for samples in alpha_samples]
    if any(not len(samples) for samples in finite_samples):
        raise ValueError("Terminal alpha samples must contain at least one finite value.")
    lower = min(float(np.quantile(samples, 0.001)) for samples in finite_samples)
    upper = max(float(np.quantile(samples, 0.999)) for samples in finite_samples)
    if np.isclose(lower, upper):
        delta = max(abs(lower) * 0.1, 1e-6)
        lower, upper = lower - delta, upper + delta
    padding = 0.08 * (upper - lower)
    lower -= padding
    upper += padding
    if grid is None:
        alpha_grid = np.linspace(lower, upper, max(int(bins), 50))
    else:
        alpha_grid = np.asarray(grid, dtype=float)
        if (
            alpha_grid.ndim != 1
            or len(alpha_grid) < 2
            or not np.all(np.isfinite(alpha_grid))
            or not np.all(np.diff(alpha_grid) > 0)
        ):
            raise ValueError("grid must be a finite, strictly increasing 1D array.")

    plt.figure(figsize=figsize)
    for item, samples in zip(
        [item for item in results if item.get('alpha_t') is not None],
        finite_samples,
    ):
        density = _gaussian_kde(samples, alpha_grid, bandwidth_scale=bandwidth_scale)
        plt.plot(alpha_grid, density, linewidth=2.0, label=item['label'])

    plt.xlabel('Terminal Alpha')
    plt.ylabel('Density')
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.show()


def compare_option_prices(results_or_cases, title='Option Price Comparison', figsize=(10, 5)):
    results = as_results(results_or_cases)

    plt.figure(figsize=figsize)
    for item in results:
        plt.plot(item['strikes'], item['prices'], marker='o', label=item['label'])

        params = item.get('params', {})
        if _analytic_supported(params, item.get('model', '')):
            analytic_prices = _analytic_otm_payoffs(params, item['strikes'])
            finite = np.isfinite(analytic_prices)
            if np.any(finite):
                plt.plot(
                    np.asarray(item['strikes'])[finite],
                    analytic_prices[finite],
                    linestyle='--',
                    linewidth=2.0,
                    label=f"{item['label']} (analytic)",
                )

    atm = None
    if results:
        atm = float(results[0].get('params', {}).get('S0', results[0]['strikes'][0]))
        plt.axvline(atm, color='gray', linestyle='--', linewidth=1, alpha=0.8)
        plt.text(atm, plt.ylim()[1] * 0.95, 'ATM', ha='center', va='top', color='gray')

    plt.xlabel('Strikes')
    plt.ylabel('OTM Option Price')
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.show()


def compare_model_cases(
    results_or_cases,
    show_vol=True,
    show_price=True,
    show_density=True,
    show_alpha_density=True,
    vol_title='Model Comparison',
    price_title='Option Price Comparison',
    density_title='Terminal Density Comparison',
    alpha_density_title='Terminal Alpha Distribution Comparison',
    show_analytic_density=False,
):
    precomputed = (
        isinstance(results_or_cases, dict) and 'St' in results_or_cases
    ) or (
        not isinstance(results_or_cases, dict)
        and bool(results_or_cases)
        and all(isinstance(item, dict) and 'St' in item for item in results_or_cases)
    )
    if show_analytic_density and not precomputed:
        cases = [results_or_cases] if isinstance(results_or_cases, dict) else list(results_or_cases)
        results = prepare_case_results([
            dict(case, compute_density=False) for case in cases
        ])
    else:
        results = as_results(results_or_cases)

    if show_vol:
        compare_implied_vols(results, title=vol_title)

    if show_price:
        compare_option_prices(results, title=price_title)

    if show_density:
        compare_terminal_density(
            results, title=density_title,
            show_analytic=show_analytic_density,
        )

    if show_alpha_density:
        compare_terminal_alpha_density(results, title=alpha_density_title)

    return results
