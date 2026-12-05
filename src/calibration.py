from copy import deepcopy

import numpy as np


def solve_alpha0_for_target_sigma(model_cls, params, target_sigma,
                                 low=1e-6, high=1.0,
                                 tol=1e-5, max_iter=60,
                                 n_paths=20000, dt=1e-4):
    for i in range(max_iter):
        mid = 0.5 * (low + high)
        p = deepcopy(params)
        p['alpha0'] = mid
        sigma = atm_implied_vol(model_cls, p, n_paths=n_paths, dt=dt, K=params['S0'])

        if abs(sigma - target_sigma) <= tol:
            return {
                "alpha0": mid,
                "sigma_atm": sigma,
                "matched": True,
                "iter": i,
            }

        if sigma < target_sigma:
            low = mid
        else:
            high = mid

    final_alpha0 = 0.5 * (low + high)
    final_params = deepcopy(params)
    final_params['alpha0'] = final_alpha0
    final_sigma = atm_implied_vol(model_cls, final_params, n_paths=n_paths, dt=dt, K=params['S0'])

    return {
        "alpha0": final_alpha0,
        "sigma_atm": final_sigma,
        "matched": abs(final_sigma - target_sigma) <= tol,
        "iter": max_iter,
    }


def atm_strike(params):
    """ATM strike used for the calibration target.
    For this project, ATM is the spot level S0.
    """
    return float(params.get('S0', 0.04))


def atm_implied_vol(model_cls, params, n_paths=50000, dt=1e-4, K=None):
    """Compute the ATM implied volatility for one model/parameter set."""
    from src.simulator import MonteCarloPricer

    simulator = model_cls(params)
    simulator.run(dt=dt, n_paths=n_paths)
    pricer = MonteCarloPricer(simulator)

    strike = atm_strike(params) if K is None else float(K)
    return float(pricer.implied_vol(strike, 'call'))


def calibrate_alpha0_with_fixed_ratio(
    model_cls,
    base_params,
    gamma,
    fixed_ratio,
    target_sigma,
    low=1e-6,
    high=1.0,
    tol=1e-4,
    max_iter=30,
    n_paths=50000,
    dt=1e-4,
    K=None,
):
    """Calibrate alpha0 while keeping ``nu * alpha0**gamma`` fixed.

    The returned ``params`` contain the final, fixed ``alpha0`` and ``nu``.
    During calibration, ``nu`` is recomputed from the fixed-ratio constraint
    for each trial alpha0.
    """
    if fixed_ratio <= 0:
        raise ValueError("fixed_ratio must be positive.")
    if low <= 0 or high <= low:
        raise ValueError("Require 0 < low < high for alpha0.")
    if target_sigma <= 0:
        raise ValueError("target_sigma must be positive.")
    if gamma <= 0:
        raise ValueError("gamma must be positive.")

    base = deepcopy(base_params)
    base["gamma"] = float(gamma)
    strike = atm_strike(base) if K is None else float(K)

    def evaluate(alpha0):
        nu = float(fixed_ratio) / float(alpha0) ** float(gamma)
        params = deepcopy(base)
        params["alpha0"] = float(alpha0)
        params["nu"] = nu
        sigma = atm_implied_vol(
            model_cls, params, n_paths=n_paths, dt=dt, K=strike
        )
        return sigma, params

    # This preserves the original notebook calibration rule: alpha0 is
    # updated by bisection under the assumption that ATM volatility rises
    # with alpha0. The result is checked again with the final parameters.
    last_sigma = None
    last_params = None
    for iteration in range(max_iter):
        alpha0 = 0.5 * (low + high)
        sigma, params = evaluate(alpha0)
        last_sigma, last_params = sigma, params

        if abs(sigma - target_sigma) <= tol:
            return {
                "alpha0": alpha0,
                "nu": params["nu"],
                "gamma": gamma,
                "sigma_atm": sigma,
                "matched": True,
                "iter": iteration + 1,
                "params": params,
            }

        if sigma < target_sigma:
            low = alpha0
        else:
            high = alpha0

    alpha0 = 0.5 * (low + high)
    final_sigma, final_params = evaluate(alpha0)
    return {
        "alpha0": alpha0,
        "nu": final_params["nu"],
        "gamma": gamma,
        "sigma_atm": final_sigma,
        "matched": abs(final_sigma - target_sigma) <= tol,
        "iter": max_iter,
        "params": final_params,
    }


def _default_param_bounds(param_name):
    bounds = {
        'nu': (1e-6, 5.0),
        'alpha0': (1e-6, 1.0),
        'rho': (-0.99, 0.99),
        'theta': (0.0, 5.0),
        'kappa': (1e-6, 20.0),
        'beta': (1e-6, 1.0),
        'gamma': (1e-6, 3.0),
    }
    if param_name in bounds:
        return bounds[param_name]
    return (1e-8, 10.0)


def calibrate_atm_by_param(
    model_cls,
    base_params,
    target_params,
    param_name,
    tol=1e-4,
    max_iter=25,
    n_paths=50000,
    dt=1e-4,
    K=None,
    lower_bound=None,
    upper_bound=None,
    step=0.15,
):
    """Adjust one parameter so that the ATM implied vol matches the baseline.

    This is designed for monotone parameters such as `nu`, `alpha0`, or `gamma`.
    It is intentionally simple and transparent: no complex optimizer, just a
    monotone iterative correction that moves the target parameter toward the
    baseline ATM implied vol.
    """
    if param_name not in target_params:
        raise KeyError(f"'{param_name}' not found in target_params.")

    base_sigma = atm_implied_vol(model_cls, base_params, n_paths=n_paths, dt=dt, K=K)

    lower, upper = _default_param_bounds(param_name)
    if lower_bound is not None:
        lower = lower_bound
    if upper_bound is not None:
        upper = upper_bound

    current = float(target_params[param_name])
    current = min(max(current, lower), upper)
    hist = []

    for i in range(max_iter):
        params = deepcopy(target_params)
        params[param_name] = current
        sigma = atm_implied_vol(model_cls, params, n_paths=n_paths, dt=dt, K=K)
        diff = sigma - base_sigma
        hist.append({
            'iter': i,
            'param_value': current,
            'sigma_atm': sigma,
            'diff': diff,
        })

        if abs(diff) <= tol:
            return {
                'matched': True,
                'param_name': param_name,
                'param_value': current,
                'target_sigma_atm': sigma,
                'base_sigma_atm': base_sigma,
                'iterations': i,
                'history': hist,
                'params': params,
            }

        if sigma > base_sigma:
            # for monotone cases, increasing param tends to increase ATM vol
            # in that case, we reduce the parameter
            direction = -1.0
        else:
            direction = 1.0

        # damped step relative to current magnitude
        scale = max(1e-3, abs(current) + 1e-3)
        step_size = step * scale
        current = current + direction * step_size
        current = min(max(current, lower), upper)

    final_params = deepcopy(target_params)
    final_params[param_name] = current
    final_sigma = atm_implied_vol(model_cls, final_params, n_paths=n_paths, dt=dt, K=K)

    return {
        'matched': False,
        'param_name': param_name,
        'param_value': current,
        'target_sigma_atm': final_sigma,
        'base_sigma_atm': base_sigma,
        'iterations': max_iter,
        'history': hist,
        'params': final_params,
    }


def calibrate_atm_by_nu(model_cls, base_params, target_params, tol=1e-4, max_iter=25, n_paths=50000, dt=1e-4, K=None):
    """Convenience wrapper for calibrating `nu` to match the baseline ATM volatility."""
    return calibrate_atm_by_param(
        model_cls,
        base_params,
        target_params,
        param_name='nu',
        tol=tol,
        max_iter=max_iter,
        n_paths=n_paths,
        dt=dt,
        K=K,
    )


def calibrate_atm_by_alpha0(model_cls, base_params, target_params, tol=1e-4, max_iter=25, n_paths=50000, dt=1e-4, K=None):
    """Convenience wrapper for calibrating `alpha0` to match the baseline ATM volatility."""
    return calibrate_atm_by_param(
        model_cls,
        base_params,
        target_params,
        param_name='alpha0',
        tol=tol,
        max_iter=max_iter,
        n_paths=n_paths,
        dt=dt,
        K=K,
    )


class AnalyticCalibrate:
    """Fit analytical ZABR or Hagan IVs with normalized density weights.

    ``model="zabr"`` preserves the original behavior and fits normal IVs.
    ``model="hagan"`` supports normal IVs (``iv_type="normal"``) or Hagan's
    shifted-Black IVs (``iv_type="lognormal"``). At each trial parameter set,
    the model terminal density at the market strikes is normalized to form the
    objective weights. For one market quote, the default fits only ``alpha0``.
    """

    _DEFAULT_BOUNDS = {
        "alpha0": (1e-6, 1.0),
        "nu": (0.0, 5.0),
        "rho": (-0.99, 0.99),
        "beta": (0.0, 0.999),
    }
    _CALIBRATABLE_PARAMS = frozenset(_DEFAULT_BOUNDS)

    def __init__(
        self,
        params,
        market_strikes,
        market_ivs,
        fit_params=("alpha0",),
        *,
        model="zabr",
        iv_type="normal",
        weights=None,
        bounds=None,
        n_strikes=160,
        x_padding=2.0,
        iv_tol=1e-10,
    ):
        self.params = deepcopy(params)
        self.market_strikes = np.asarray(market_strikes, dtype=float).reshape(-1)
        self.market_ivs = np.asarray(market_ivs, dtype=float).reshape(-1)
        self.fit_params = (fit_params,) if isinstance(fit_params, str) else tuple(fit_params)
        self.model = str(model).lower()
        self.iv_type = str(iv_type).lower()
        self.n_strikes = int(n_strikes)
        self.x_padding = float(x_padding)
        self.iv_tol = float(iv_tol)
        self.bounds = dict(bounds or {})
        self.quote_weight_multipliers = (
            np.ones_like(self.market_ivs)
            if weights is None
            else np.asarray(weights, dtype=float).reshape(-1)
        )
        self.result = None

        if len(self.market_strikes) == 0 or len(self.market_strikes) != len(self.market_ivs):
            raise ValueError("market_strikes and market_ivs must have equal nonzero lengths.")
        if self.model not in ("zabr", "hagan"):
            raise ValueError("model must be 'zabr' or 'hagan'.")
        if self.iv_type not in ("normal", "lognormal"):
            raise ValueError("iv_type must be 'normal' or 'lognormal'.")
        if self.model == "zabr" and self.iv_type != "normal":
            raise ValueError("ZABR analytical calibration currently supports normal IVs only.")
        if not np.all(np.isfinite(self.market_strikes)):
            raise ValueError("market_strikes must contain only finite values.")
        if not np.all(np.isfinite(self.market_ivs)) or np.any(self.market_ivs < 0):
            raise ValueError("market_ivs must contain finite, nonnegative IVs.")
        if len(self.quote_weight_multipliers) != len(self.market_ivs):
            raise ValueError("weights must have one entry per market IV.")
        if (
            not np.all(np.isfinite(self.quote_weight_multipliers))
            or np.any(self.quote_weight_multipliers <= 0)
        ):
            raise ValueError("weights must be finite and positive.")
        if not self.fit_params or len(set(self.fit_params)) != len(self.fit_params):
            raise ValueError("fit_params must contain distinct parameter names.")
        unsupported = set(self.fit_params) - self._CALIBRATABLE_PARAMS
        if unsupported:
            raise ValueError(
                "Only alpha0, nu, rho, and beta can be calibrated analytically; "
                f"unsupported: {sorted(unsupported)}."
            )
        if len(self.market_ivs) < len(self.fit_params):
            raise ValueError("Need at least as many market IV quotes as fitted parameters.")
        if self.n_strikes < 4:
            raise ValueError("n_strikes must be at least 4.")
        if not np.isfinite(self.x_padding) or self.x_padding <= 0:
            raise ValueError("x_padding must be finite and positive.")
        if not np.isfinite(self.iv_tol) or self.iv_tol <= 0:
            raise ValueError("iv_tol must be finite and positive.")
        if float(self.params.get("T", 0.0)) <= 0:
            raise ValueError("params['T'] must be positive.")
        if not np.isclose(float(self.params.get("gamma", 1.0)), 1.0):
            raise ValueError("Analytic calibration currently requires gamma=1.")
        if (
            not np.isclose(float(self.params.get("theta", 0.0)), 0.0)
            or not np.isclose(float(self.params.get("kappa", 0.0)), 0.0)
        ):
            raise ValueError("Analytic calibration does not support mean reversion.")

        shifted_strikes = self.market_strikes + float(self.params.get("shift", 0.0))
        if self.model == "hagan" and np.any(shifted_strikes <= 0):
            raise ValueError("Hagan market strikes plus shift must be positive.")
        if self.model == "zabr" and np.any(shifted_strikes < 0):
            raise ValueError("Market strikes plus shift must be nonnegative.")

    def _bounds_arrays(self):
        lower = []
        upper = []
        for name in self.fit_params:
            lo, hi = self.bounds.get(name, self._DEFAULT_BOUNDS[name])
            lo, hi = float(lo), float(hi)
            if not np.isfinite(lo) or not np.isfinite(hi) or lo >= hi:
                raise ValueError(f"Invalid bounds for {name}: {(lo, hi)}.")
            if name == "alpha0" and lo <= 0:
                raise ValueError("alpha0 bounds must be strictly positive.")
            if name == "nu" and lo < 0:
                raise ValueError("nu bounds must be nonnegative.")
            if name == "rho" and (lo <= -1 or hi >= 1):
                raise ValueError("rho bounds must lie strictly inside (-1, 1).")
            if name == "beta" and (lo < 0 or hi >= 1):
                raise ValueError("beta bounds must lie within [0, 1).")
            lower.append(lo)
            upper.append(hi)
        return np.asarray(lower), np.asarray(upper)

    def _params_from_vector(self, values):
        fitted = deepcopy(self.params)
        for name, value in zip(self.fit_params, values):
            fitted[name] = float(value)
        return fitted

    def _model_ivs_and_density(self, params=None):
        """Evaluate analytical IVs and density at all market strikes."""
        params = deepcopy(self.params if params is None else params)
        if self.model == "zabr":
            from src.analyticalZABR import ZABRAnalytic

            analytic = ZABRAnalytic(params)
            shifted_forward = float(params["S0"]) + float(params.get("shift", 0.0))
            shifted_market_strikes = self.market_strikes + float(params.get("shift", 0.0))
            k_max = max(5.0 * shifted_forward, float(np.max(shifted_market_strikes)) * 1.01)
            k_max = max(k_max, shifted_forward * (1.0 + 1e-6))
            x_at_market_strikes = np.asarray(
                [analytic.coordinates(float(strike))[2] for strike in shifted_market_strikes],
                dtype=float,
            )
            x_padding = self.x_padding * np.sqrt(float(params["T"]))
            x_window = (
                float(np.min(x_at_market_strikes) - x_padding),
                float(np.max(x_at_market_strikes) + x_padding),
            )
            analytic.solve_spline_system(
                n_strikes=self.n_strikes,
                k_min=0.0,
                k_max=k_max,
                x_window=x_window,
            )

            grid_min = float(analytic.k_grid[0] - analytic.shift)
            grid_max = float(analytic.k_grid[-1] - analytic.shift)
            outside = (self.market_strikes < grid_min) | (self.market_strikes > grid_max)
            if np.any(outside):
                bad = self.market_strikes[outside]
                raise ValueError(
                    "Market strikes fall outside the analytical spline range "
                    f"[{grid_min:g}, {grid_max:g}]: {bad.tolist()}."
                )

            model_ivs = np.asarray(
                [analytic.implied_vol(float(strike), tol=self.iv_tol) for strike in self.market_strikes],
                dtype=float,
            )
            gammas = np.asarray(analytic.terminal_density(self.market_strikes), dtype=float)
        else:
            from src.hagan import HaganAnalytic

            analytic = HaganAnalytic(params)
            if self.iv_type == "normal":
                model_ivs = np.asarray(
                    [analytic.normal_implied_vol(float(strike), tol=self.iv_tol)
                     for strike in self.market_strikes],
                    dtype=float,
                )
            else:
                model_ivs = np.asarray(
                    [analytic.implied_vol(float(strike), tol=self.iv_tol)
                     for strike in self.market_strikes],
                    dtype=float,
                )
            gammas = np.asarray(analytic.terminal_density(self.market_strikes), dtype=float)

        if not np.all(np.isfinite(model_ivs)):
            raise ValueError("Analytical model returned a non-finite implied volatility.")
        if not np.all(np.isfinite(gammas)):
            raise ValueError("Analytical model returned a non-finite density weight.")

        # Numerical density estimates can be slightly negative in the tails;
        # negative values cannot be objective weights, so clip them to zero.
        gammas = np.maximum(gammas, 0.0)
        if not np.any(gammas > 0):
            raise ValueError("Analytical density is zero at every market strike.")
        return model_ivs, gammas

    def model_ivs(self, params=None):
        """Evaluate model IVs at the market strikes for a parameter set."""
        model_ivs, _ = self._model_ivs_and_density(params)
        return model_ivs

    def model_gammas(self, params=None):
        """Return ``C_KK`` density values at original-coordinate strikes."""
        _, gammas = self._model_ivs_and_density(params)
        return gammas

    def gamma_weights(self, params=None):
        """Return the normalized density weights used by the objective."""
        _, gammas = self._model_ivs_and_density(params)
        raw_weights = gammas * self.quote_weight_multipliers
        total = float(raw_weights.sum())
        if not np.isfinite(total) or total <= 0:
            raise ValueError("Cannot normalize analytical density weights.")
        return raw_weights / total

    def _residuals(self, values):
        fitted_params = self._params_from_vector(values)
        model_ivs, gammas = self._model_ivs_and_density(fitted_params)
        raw_weights = gammas * self.quote_weight_multipliers
        total = float(raw_weights.sum())
        if not np.isfinite(total) or total <= 0:
            raise ValueError("Cannot normalize analytical density weights.")
        weights = raw_weights / total
        return np.sqrt(weights) * (model_ivs - self.market_ivs)

    def calibrate(self, *, max_nfev=200, loss="linear", diff_step=1e-3):
        """Optimize the selected model parameters against market IV quotes."""
        from scipy.optimize import least_squares

        lower, upper = self._bounds_arrays()
        initial = np.asarray([float(self.params[name]) for name in self.fit_params])
        if np.any(initial < lower) or np.any(initial > upper):
            raise ValueError("Initial fitted parameters must lie inside their bounds.")

        optimum = least_squares(
            self._residuals,
            initial,
            bounds=(lower, upper),
            x_scale="jac",
            max_nfev=max_nfev,
            loss=loss,
            diff_step=diff_step,
        )
        fitted_params = self._params_from_vector(optimum.x)
        model_ivs, gammas = self._model_ivs_and_density(fitted_params)
        residuals = model_ivs - self.market_ivs
        raw_weights = gammas * self.quote_weight_multipliers
        weights = raw_weights / raw_weights.sum()
        self.result = {
            "model": self.model,
            "iv_type": self.iv_type,
            "params": fitted_params,
            "fit_params": self.fit_params,
            "market_strikes": self.market_strikes.copy(),
            "market_ivs": self.market_ivs.copy(),
            "model_ivs": model_ivs,
            "gammas": gammas,
            "weights": weights,
            "residuals": residuals,
            "rmse": float(np.sqrt(np.mean(residuals**2))),
            "weighted_rmse": float(np.sqrt(np.sum(weights * residuals**2))),
            "success": bool(optimum.success),
            "message": str(optimum.message),
            "nfev": int(optimum.nfev),
            "optimizer": optimum,
        }
        return self.result
