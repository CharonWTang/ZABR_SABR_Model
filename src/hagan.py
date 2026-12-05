"""Hagan SABR lognormal implied volatility, call prices and implied density.

Reference: Hagan et al., Managing Smile Risk (2002), equations (2.16)-(2.18).
https://lesniewski.us/papers/published/ManagingSmileRisk.pdf

Prices are undiscounted, matching the project's forward-price MC and ODE.
The density is the full strike derivative of the smile-dependent call price;
it is not Black's constant-volatility density and is not clipped/normalized.
"""

import numpy as np
from scipy.special import ndtr


def _sabr_inputs(params):
    alpha = float(params["alpha0"])
    beta = float(params["beta"])
    nu = float(params["nu"])
    rho = float(params["rho"])
    maturity = float(params["T"])
    shift = float(params.get("shift", 0.0))
    forward = float(params["S0"]) + shift
    if not np.all(np.isfinite([alpha, beta, nu, rho, maturity, shift, forward])):
        raise ValueError("Hagan parameters must be finite.")
    if not np.isclose(float(params.get("gamma", 1.0)), 1.0):
        raise NotImplementedError("The Hagan SABR formula requires gamma=1.")
    if not np.isclose(float(params.get("theta", 0.0)), 0.0) or not np.isclose(
        float(params.get("kappa", 0.0)), 0.0
    ):
        raise NotImplementedError("The Hagan SABR formula excludes mean reversion.")
    if alpha <= 0 or maturity <= 0 or forward <= 0:
        raise ValueError("Require alpha0 > 0, T > 0 and S0 + shift > 0.")
    if not 0 <= beta <= 1 or nu < 0 or not -1 < rho < 1:
        raise ValueError("Require 0 <= beta <= 1, nu >= 0 and -1 < rho < 1.")
    return forward, alpha, beta, nu, rho, maturity, shift


def hagan_lognormal_vol(strikes, params):
    """Hagan (2.17), with the ATM/nu=0 limit of z/x(z) evaluated smoothly.

    ``strikes`` are unshifted asset strikes, in the same units as params['S0'].
    Both forward and strikes are shifted before applying the formula.
    """
    forward, alpha, beta, nu, rho, maturity, shift = _sabr_inputs(params)
    strike = np.asarray(strikes, dtype=float) + shift
    if np.any(~np.isfinite(strike)) or np.any(strike <= 0):
        raise ValueError("Hagan implied volatility requires strike + shift > 0.")

    one_minus_beta = 1.0 - beta
    log_fk = np.log(forward / strike)
    fk_power = (forward * strike) ** (0.5 * one_minus_beta)
    z = (nu / alpha) * fk_power * log_fk

    # asinh is algebraically equivalent to the paper's logarithm and avoids
    # cancellation in sqrt(1 - 2*rho*z + z*z) + z - rho for negative z.
    rho_scale = np.sqrt(1.0 - rho * rho)
    x_z = np.arcsinh((z - rho) / rho_scale) + np.arcsinh(rho / rho_scale)
    small = np.abs(z) < 1e-5
    z_over_x = np.ones_like(z)
    np.divide(z, x_z, out=z_over_x, where=~small)
    z_over_x = np.where(
        small,
        1.0 - 0.5 * rho * z + (2.0 - 3.0 * rho * rho) * z * z / 12.0,
        z_over_x,
    )

    log_term = one_minus_beta * one_minus_beta * log_fk * log_fk
    denominator = fk_power * (1.0 + log_term / 24.0 + log_term**2 / 1920.0)
    time_correction = 1.0 + maturity * (
        one_minus_beta**2 * alpha**2 / (24.0 * fk_power**2)
        + rho * beta * nu * alpha / (4.0 * fk_power)
        + (2.0 - 3.0 * rho**2) * nu**2 / 24.0
    )
    vol = alpha * z_over_x * time_correction / denominator
    if np.any(~np.isfinite(vol)) or np.any(vol <= 0):
        raise ValueError("The Hagan approximation gives nonpositive/nonfinite volatility.")
    return vol


def hagan_call_price(strikes, params):
    """Undiscounted shifted-Black call using the strike-dependent Hagan IV."""
    forward, _, _, _, _, maturity, shift = _sabr_inputs(params)
    strikes = np.asarray(strikes, dtype=float)
    shifted_strikes = strikes + shift
    if np.any(~np.isfinite(shifted_strikes)) or np.any(shifted_strikes < 0):
        raise ValueError("Call strikes must satisfy strike + shift >= 0.")

    # At the absorbing boundary, the forward call payoff has value forward.
    prices = np.full_like(shifted_strikes, forward)
    positive = shifted_strikes > 0
    k = shifted_strikes[positive]
    stddev = hagan_lognormal_vol(strikes[positive], params) * np.sqrt(maturity)
    d1 = np.log(forward / k) / stddev + 0.5 * stddev
    d2 = d1 - stddev
    call = forward * ndtr(d1) - k * ndtr(d2)
    put = k * ndtr(-d2) - forward * ndtr(-d1)
    prices[positive] = np.where(k >= forward, call, forward - k + put)
    return prices


def hagan_terminal_density(strikes, params, relative_step=1e-3):
    """Compute d^2 C_Hagan / dK^2 with a five-point central difference.

    The implied volatility is recalculated at every bumped strike. The step
    adapts to the shifted strike and stays strictly above the zero boundary.
    This is the raw continuous density approximation; no atom is assigned.
    Negative density values, if present, are retained for comparison.
    """
    forward, _, _, _, _, _, shift = _sabr_inputs(params)
    strikes = np.asarray(strikes, dtype=float)
    shifted_strikes = strikes + shift
    if np.any(~np.isfinite(shifted_strikes)) or np.any(shifted_strikes <= 0):
        raise ValueError("Evaluate Hagan density only where strike + shift > 0.")
    if not np.isfinite(relative_step) or not 0 < relative_step < 0.1:
        raise ValueError("relative_step must lie between 0 and 0.1.")
    h = np.minimum(relative_step * np.maximum(forward, shifted_strikes),
                   0.2 * shifted_strikes)
    center = hagan_call_price(strikes, params)
    near_pair = (hagan_call_price(strikes + h, params) - center
                 + hagan_call_price(strikes - h, params) - center)
    far_pair = (hagan_call_price(strikes + 2 * h, params) - center
                + hagan_call_price(strikes - 2 * h, params) - center)
    return (16.0 * near_pair - far_pair) / (12.0 * h * h)


class HaganAnalytic:
    """Hagan SABR model with an interface parallel to ``ZABRAnalytic``.

    ``implied_vol`` returns Hagan's shifted-Black (lognormal) volatility.
    ``normal_implied_vol`` converts the same model price to a Bachelier
    volatility, which is the quote convention used by the project's ZABR
    market calibrator.
    """

    def __init__(self, params):
        self.params = dict(params)
        self.original_S0 = float(params["S0"])
        self.shift = float(params.get("shift", 0.0))
        self.S0 = self.original_S0 + self.shift
        self.T = float(params["T"])
        self.alpha0 = float(params["alpha0"])
        self.beta = float(params["beta"])
        self.nu = float(params["nu"])
        self.rho = float(params["rho"])
        # Validate once at construction so malformed model settings fail early.
        _sabr_inputs(self.params)

    def lognormal_vol(self, K):
        """Return the Hagan shifted-Black volatility at strike ``K``."""
        return hagan_lognormal_vol(K, self.params)

    def call_price(self, K):
        """Return undiscounted call prices in original strike coordinates."""
        return hagan_call_price(K, self.params)

    def price(self, K, option_type="call"):
        """Return a call or put price, using shifted put-call parity."""
        K = float(K)
        option_type = str(option_type).lower()
        if option_type not in ("call", "put"):
            raise ValueError("option_type must be 'call' or 'put'.")
        call = float(self.call_price(K))
        if option_type == "call":
            return call
        return call - self.original_S0 + K

    def otm_price(self, K):
        """Return the OTM option price, matching the Monte Carlo comparison."""
        K = float(K)
        option_type = "call" if K >= self.original_S0 else "put"
        return self.price(K, option_type=option_type)

    @staticmethod
    def _normal_price(forward, strike, sigma, maturity, option_type):
        intrinsic = max(forward - strike, 0.0) if option_type == "call" else max(strike - forward, 0.0)
        if sigma <= 0:
            return intrinsic
        std = sigma * np.sqrt(maturity)
        z = (forward - strike) / std
        pdf = np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)
        if option_type == "call":
            return (forward - strike) * ndtr(z) + std * pdf
        return (strike - forward) * ndtr(-z) + std * pdf

    def implied_vol(
        self,
        K,
        option_type=None,
        market_price=None,
        tol=1e-8,
        max_iter=100,
    ):
        """Return Hagan's lognormal IV, or invert an external shifted-Black price.

        For the model's own price, the Hagan formula is returned directly.
        Pass ``market_price`` to invert a supplied shifted-Black call or put.
        """
        if tol <= 0 or max_iter < 1:
            raise ValueError("tol and max_iter must be positive.")
        if market_price is None:
            result = np.asarray(self.lognormal_vol(K), dtype=float)
            return float(result) if result.ndim == 0 else result
        K = float(K)
        if option_type is None:
            option_type = "call" if K >= self.original_S0 else "put"
        option_type = str(option_type).lower()
        if option_type not in ("call", "put"):
            raise ValueError("option_type must be 'call' or 'put'.")

        forward = self.S0
        strike = K + self.shift
        market_price = float(market_price)
        if not np.isfinite(market_price) or strike <= 0:
            return np.nan

        def black_price(vol):
            if vol <= 0:
                intrinsic = max(forward - strike, 0.0)
                return intrinsic if option_type == "call" else max(strike - forward, 0.0)
            std = vol * np.sqrt(self.T)
            d1 = np.log(forward / strike) / std + 0.5 * std
            d2 = d1 - std
            if option_type == "call":
                return forward * ndtr(d1) - strike * ndtr(d2)
            return strike * ndtr(-d2) - forward * ndtr(-d1)

        intrinsic = black_price(0.0)
        if market_price < intrinsic - tol:
            return np.nan
        if market_price <= intrinsic + 1e-14:
            return 0.0
        low, high = 0.0, 1.0
        while black_price(high) < market_price and high < 1e3:
            high *= 2.0
        if black_price(high) < market_price:
            return np.nan
        for _ in range(max_iter):
            mid = 0.5 * (low + high)
            value = black_price(mid)
            if abs(value - market_price) <= tol:
                return mid
            if value < market_price:
                low = mid
            else:
                high = mid
        return 0.5 * (low + high)

    def normal_implied_vol(
        self,
        K,
        option_type=None,
        market_price=None,
        tol=1e-8,
        max_iter=100,
    ):
        """Return the Bachelier IV of this model's option price.

        This method lets Hagan calibrate directly to the normal IV quotes used
        by the supplied market-data notebook. ``option_type`` defaults to the
        OTM side; ``market_price`` can be provided to invert another price.
        """
        K = float(K)
        if option_type is None:
            option_type = "call" if K >= self.original_S0 else "put"
        option_type = str(option_type).lower()
        if option_type not in ("call", "put"):
            raise ValueError("option_type must be 'call' or 'put'.")
        if tol <= 0 or max_iter < 1:
            raise ValueError("tol and max_iter must be positive.")
        if market_price is None:
            market_price = self.price(K, option_type=option_type)
        market_price = float(market_price)
        if not np.isfinite(market_price) or self.T <= 0:
            return np.nan

        forward = self.original_S0
        intrinsic = self._normal_price(forward, K, 0.0, self.T, option_type)
        if market_price < intrinsic - tol:
            return np.nan
        if market_price <= intrinsic + 1e-14:
            return 0.0
        low, high = 0.0, max(float(self.lognormal_vol(K)) * max(forward, 1e-6), 1e-8)
        while (
            self._normal_price(forward, K, high, self.T, option_type) < market_price
            and high < 1e3
        ):
            high *= 2.0
        if self._normal_price(forward, K, high, self.T, option_type) < market_price:
            return np.nan
        for _ in range(max_iter):
            mid = 0.5 * (low + high)
            value = self._normal_price(forward, K, mid, self.T, option_type)
            if abs(value - market_price) <= tol:
                return mid
            if value < market_price:
                low = mid
            else:
                high = mid
        return 0.5 * (low + high)

    def terminal_density(self, K, relative_step=1e-3):
        """Return the smile-dependent call-price second derivative at ``K``."""
        return hagan_terminal_density(K, self.params, relative_step=relative_step)

    def terminal_density_grid(self, n_strikes=200, k_min=0.0, k_max=None):
        """Return a strike grid and the corresponding numerical density."""
        if n_strikes < 4:
            raise ValueError("n_strikes must be at least 4.")
        lower = max(
            float(k_min),
            -self.shift + max(1e-12, abs(self.shift) * 1e-12),
        )
        if k_max is None:
            k_max = 5.0 * self.S0 - self.shift
        k_max = float(k_max)
        if not lower < self.original_S0 < k_max:
            raise ValueError("Require a strike range around S0 with strike + shift > 0.")
        strikes = np.linspace(lower, k_max, int(n_strikes))
        return strikes, np.asarray(self.terminal_density(strikes), dtype=float)
