import math

import numpy as np
from abc import ABCMeta, abstractmethod
from scipy.special import erfcx
from scipy.optimize import brentq
from scipy.interpolate import CubicHermiteSpline


class _RightExponentialTail:
    """Use the cubic spline on the left and a matched exponential on the right."""

    def __init__(self, spline, start, value, rate):
        self._spline = spline
        self.start = float(start)
        self.value = float(value)
        self.rate = float(rate)

    @staticmethod
    def _as_original_shape(values, original):
        return values.item() if np.ndim(original) == 0 else values

    def __call__(self, k, nu=0, extrapolate=None):
        if nu:
            return self.derivative(nu)(k)

        original = k
        k = np.asarray(k, dtype=float)
        left_values = np.asarray(self._spline(k), dtype=float)
        right_values = self.value * np.exp(
            -self.rate * np.maximum(k - self.start, 0.0)
        )
        values = np.where(k <= self.start, left_values, right_values)
        return self._as_original_shape(values, original)

    def derivative(self, nu=1):
        if nu == 0:
            return self
        left_derivative = self._spline.derivative(nu)

        def evaluate(k):
            original = k
            k = np.asarray(k, dtype=float)
            left_values = np.asarray(left_derivative(k), dtype=float)
            right_values = (
                (-self.rate) ** nu
                * self.value
                * np.exp(-self.rate * np.maximum(k - self.start, 0.0))
            )
            values = np.where(k <= self.start, left_values, right_values)
            return self._as_original_shape(values, original)

        return evaluate


class StochasticVolAnalytic(metaclass=ABCMeta):

    def __init__(self, params):
        self.alpha0 = params['alpha0']
        self.shift = float(params.get('shift', 0.0))

        # Original forward
        self.original_S0 = float(params['S0'])

        # Shifted forward for all internal calculations
        self.S0 = self.original_S0 + self.shift

        if self.S0 <= 0:
            raise ValueError("S0 + shift must be positive")

        self.rho = params['rho']
        self.nu = params['nu']
        self.T = params['T']

    @abstractmethod
    def sigma(self, k):
        # Local vol shape, excluding alpha0
        pass

    @abstractmethod
    def integral1OverSigma(self, a, b):
        # Integral of 1/sigma(u) from a to b
        pass

    def coordinates(self, k):
        """Equation (2.8): return y, J(y), x."""

        z = self.alpha0

        # Step 1: calculate y
        y = self.integral1OverSigma(k, self.S0) / z

        # Step 2: calculate J(y)
        w = self.nu * y
        J = np.sqrt(1 + w**2 - 2*self.rho*w)

        # Step 3: calculate x
        if self.nu == 0:
            x = y
        else:
            
            scale = np.sqrt(1.0 - self.rho**2)
            x = (
                np.arcsinh((w - self.rho) / scale)
                + np.arcsinh(self.rho / scale)
            ) / self.nu

        return y, J, x

    def sigma_head(self, k):
        """Equivalent short-time local vol."""

        y, J, x = self.coordinates(k)

        return self.alpha0 * self.sigma(k) * J

    def thetasquare(self, k):
        """Equation (2.14): adjusted theta squared."""

        y, J, x = self.coordinates(k)

        sigma_hat = self.alpha0 * self.sigma(k) * J
        xi = abs(x) / np.sqrt(self.T)

        # Stable Mills ratio
        mills = np.sqrt(np.pi / 2) * erfcx(
            xi / np.sqrt(2)
        )
        correction = 2 * (1 - xi * mills)

        # Large-xi asymptotic expansion
        if xi > 15:
            correction = 2 * (
                xi**-2 - 3*xi**-4
                + 15*xi**-6 - 105*xi**-8
            )

        return sigma_hat**2 * correction
    
    # now let's into the spine 
    # given we have to invert x to k then do the invert function
    def y_from_x(self, x):
        x = np.asarray(x, dtype=float)

        if self.nu == 0:
            return x

        u = np.expm1(self.nu * x)

        y = (
            u * (2.0 + (1.0 - self.rho) * u)
            / (2.0 * self.nu * (1.0 + u))
        )

        return y

    def k_from_y(self, y, k_min, k_max):
        #Invert y -> k for arbitrary positive sigma(k).
        def objective(k):
            return (
                self.integral1OverSigma(k, self.S0)
                - self.alpha0 * y
            )

        if not k_min < self.S0 < k_max:
            raise ValueError("Require k_min < S0 < k_max")

        f_min = objective(k_min)
        f_max = objective(k_max)

        if np.isclose(f_min, 0.0, atol=1e-12, rtol=0):
            return k_min
        if np.isclose(f_max, 0.0, atol=1e-12, rtol=0):
            return k_max

        if f_min * f_max > 0:
            raise ValueError(
                "y is outside the reachable range "
                "of the specified strike domain"
            )

        return brentq(objective, k_min, k_max)


    
    

    def construct_strike_grid(self, n_strikes=100, k_min=0, k_max=None, x_window=None):
        if k_max is None:
            k_max = 5.0 * self.S0
        if n_strikes < 4:
            raise ValueError("n_strikes must be at least 4")
        if not 0 <= k_min < self.S0 < k_max:
            raise ValueError("Require 0 <= k_min < S0 < k_max")
        if x_window is None:
            x_lower, x_upper = -5 * np.sqrt(self.T), 4 * np.sqrt(self.T)
        else:
            x_lower, x_upper = map(float, x_window)
            if not np.isfinite(x_lower) or not np.isfinite(x_upper) or x_lower >= x_upper:
                raise ValueError("x_window must contain finite increasing x bounds.")

        # Build a uniform grid in transformed x, then map it back to strikes.
        x_min = max(x_lower, self.coordinates(k_max)[2])
        x_max = min(x_upper, self.coordinates(k_min)[2])
        if x_min >= x_max:
            raise ValueError("The requested x_window does not overlap the strike domain.")

        x_grid = np.linspace(x_min, x_max, n_strikes)
        y_grid = self.y_from_x(x_grid)

        k_grid = np.array([
            self.k_from_y(y, k_min, k_max)
            for y in y_grid
            ])  

        # x(k) decreases with k
        k_grid = k_grid[::-1]
        return k_grid

        
    def build_spline_system(self, k_grid):
        k = np.asarray(k_grid, dtype=float)
        N = len(k)

        if N < 4 or np.any(np.diff(k) <= 0):
            raise ValueError("Need at least 4 increasing strikes")

        A = np.zeros((2*N, 2*N))
        rhs = np.zeros(2*N)

        g = 0.5 * self.T * np.array([
            self.thetasquare(ki) for ki in k
        ])
        b = np.maximum(self.S0 - k, 0.0)

        # Second derivatives at either end of interval i
        def d2(i, side):
            h = k[i+1] - k[i]
            idx = [2*i, 2*i+1, 2*i+2, 2*i+3]

            if side == "left":
                coeff = [-6/h**2, -4/h, 6/h**2, -2/h]
            else:
                coeff = [6/h**2, 2/h, -6/h**2, 4/h]

            return idx, coeff

        # Third derivative on interval i
        def d3(i):
            h = k[i+1] - k[i]
            idx = [2*i, 2*i+1, 2*i+2, 2*i+3]
            coeff = [
                12/h**3, 6/h**2,
                -12/h**3, 6/h**2
            ]
            return idx, coeff

        def add_terms(row, terms, factor=1.0):
            idx, coeff = terms
            A[row, idx] += factor * np.asarray(coeff)

        # 1. ODE at every node: f_i - g_i*C''_i = b_i
        for i in range(N):
            A[i, 2*i] = 1.0

            if i < N-1:
                add_terms(i, d2(i, "left"), -g[i])
            else:
                add_terms(i, d2(N-2, "right"), -g[i])

            rhs[i] = b[i]

        # 2. C'' continuity at interior nodes
        for i in range(1, N-1):
            row = N + i - 1
            add_terms(row, d2(i-1, "right"))
            add_terms(row, d2(i, "left"), -1.0)

        # 3. Not-a-knot: first two intervals
        add_terms(2*N-2, d3(0))
        add_terms(2*N-2, d3(1), -1.0)

        # 4. Not-a-knot: last two intervals
        add_terms(2*N-1, d3(N-3))
        add_terms(2*N-1, d3(N-2), -1.0)

        # Row scaling to reduce coefficient magnitude imbalance
        scale = np.maximum(np.max(np.abs(A), axis=1), 1.0)
        A = A / scale[:, None]
        rhs = rhs / scale

        return A, rhs
    def solve_spline_system(self, n_strikes=100, k_min=0, k_max=None, x_window=None):
        if k_max is None:
            k_max = 5.0 * self.S0
        k_grid = self.construct_strike_grid(
            n_strikes, k_min, k_max, x_window=x_window
        )
        A, rhs = self.build_spline_system(k_grid)
        solution = np.linalg.solve(A, rhs)
        f = solution[0::2]     # Call prices
        df = solution[1::2]    # First derivatives

        spline = CubicHermiteSpline(k_grid, f, df)
        k_grid, spline = self._repair_right_tail(k_grid, spline)
        self.k_grid = k_grid
        self.call_price_spline = spline
        return k_grid, spline

    def _repair_right_tail(self, k_grid, spline):
        """Replace an arbitrage-violating right tail with a nonnegative one.

        The not-a-knot solution can produce negative density in the final
        strike buckets. When possible, continue it with an exponential call
        tail where value, slope, and curvature match exactly. A nonnegative
        piecewise-linear density tail is used as a fallback.
        """
        k_grid = np.asarray(k_grid, dtype=float)
        first_strike = int(np.searchsorted(k_grid, self.S0, side="left"))
        if first_strike >= len(k_grid) - 1:
            return k_grid, spline

        # Inspect between nodes as well as at them so a short negative-density
        # excursion cannot slip through just because both endpoint values are
        # nonnegative.
        bad_interval = None
        for i in range(first_strike, len(k_grid) - 1):
            probe = np.linspace(k_grid[i], k_grid[i + 1], 9)
            calls = np.asarray(spline(probe), dtype=float)
            slopes = np.asarray(spline.derivative(1)(probe), dtype=float)
            density = np.asarray(spline.derivative(2)(probe), dtype=float)
            if np.any(calls < -1e-12) or np.any(slopes > 1e-12) or np.any(density < -1e-10):
                bad_interval = i
                break

        if bad_interval is None:
            return k_grid, spline

        # Join an exponential call-price tail where the spline's value, slope,
        # and curvature satisfy C*C'' = (C')^2. At this point an exponential
        # preserves all three quantities and remains positive and convex for
        # the entire unbounded right tail.
        ratio = np.full(len(k_grid), np.nan)
        calls = np.asarray(spline(k_grid), dtype=float)
        slopes = np.asarray(spline.derivative(1)(k_grid), dtype=float)
        density = np.asarray(spline.derivative(2)(k_grid), dtype=float)
        valid_nodes = (calls > 0.0) & (slopes < 0.0) & (density > 0.0)
        ratio[valid_nodes] = (
            calls[valid_nodes] * density[valid_nodes] / slopes[valid_nodes] ** 2
        )
        exponential_join = None
        for i in range(first_strike, bad_interval + 1):
            if not (valid_nodes[i] and valid_nodes[i + 1]):
                continue
            if ratio[i] < 1.0 or ratio[i + 1] > 1.0:
                continue

            def matching_condition(strike):
                call = float(spline(strike))
                slope = float(spline.derivative(1)(strike))
                curvature = float(spline.derivative(2)(strike))
                return call * curvature - slope**2

            start = brentq(matching_condition, k_grid[i], k_grid[i + 1])
            call = float(spline(start))
            slope = float(spline.derivative(1)(start))
            rate = -slope / call
            if call > 0.0 and rate > 0.0:
                exponential_join = (start, call, rate)

        if exponential_join is not None:
            start, call, rate = exponential_join
            return k_grid, _RightExponentialTail(spline, start, call, rate)

        # Move left until the tail constraints have a feasible nonnegative
        # piecewise-linear density solution. Prefer the latest feasible join.
        for i in range(bad_interval, first_strike - 1, -1):
            start = k_grid[i]
            call = float(spline(start))
            tail_mass = float(-spline.derivative(1)(start))
            density_start = float(spline.derivative(2)(start))
            if call <= 0.0 or tail_mass <= 0.0 or density_start <= 0.0:
                continue

            discriminant = 9.0 * tail_mass**2 - 12.0 * density_start * call
            if discriminant < 0.0:
                continue

            # This stable form is the smaller positive root of the matching
            # equations for the tail length.
            tail_length = 12.0 * call / (
                3.0 * tail_mass + np.sqrt(discriminant)
            )
            if not np.isfinite(tail_length) or tail_length <= 0.0:
                continue

            midpoint_density = 2.0 * tail_mass / tail_length - density_start / 2.0
            if midpoint_density < 0.0:
                continue

            midpoint = start + 0.5 * tail_length
            endpoint = start + tail_length
            if midpoint <= start or endpoint <= midpoint:
                continue

            first_half_slope = 2.0 * (midpoint_density - density_start) / tail_length
            midpoint_call = (
                call - tail_mass * (0.5 * tail_length)
                + density_start * (0.5 * tail_length) ** 2 / 2.0
                + first_half_slope * (0.5 * tail_length) ** 3 / 6.0
            )
            midpoint_tail_mass = tail_mass - (
                density_start * (0.5 * tail_length)
                + first_half_slope * (0.5 * tail_length) ** 2 / 2.0
            )

            repaired_grid = np.concatenate((
                k_grid[:i + 1], [midpoint, endpoint]
            ))
            repaired_calls = np.concatenate((
                np.asarray(spline(k_grid[:i + 1]), dtype=float),
                [midpoint_call, 0.0],
            ))
            repaired_slopes = np.concatenate((
                np.asarray(spline.derivative(1)(k_grid[:i + 1]), dtype=float),
                [-midpoint_tail_mass, 0.0],
            ))
            return repaired_grid, CubicHermiteSpline(
                repaired_grid, repaired_calls, repaired_slopes
            )

        # Preserve the original solution if the matching conditions are
        # infeasible for every available node; callers can then inspect the
        # unchanged raw grid rather than receiving a fabricated tail.
        return k_grid, spline

    def density(self, k):
        """Return the continuous terminal density as the second call derivative.

        ``k`` is in the shifted coordinate used internally by ``sigma(k)``.
        Use ``terminal_density(K)`` when strikes are in original coordinates.
        Build the call-price spline with ``solve_spline_system`` before calling.
        """
        if not hasattr(self, "call_price_spline"):
            raise RuntimeError("Call solve_spline_system() before requesting density.")
        return self.call_price_spline.derivative(2)(k)

    def terminal_density(self, K):
        """Return terminal density at original, unshifted strike(s) ``K``."""
        K = np.asarray(K, dtype=float)
        k = K + self.shift

        if not hasattr(self, "call_price_spline"):
            self.solve_spline_system()
        if np.any(k < self.k_grid[0]) or np.any(k > self.k_grid[-1]):
            raise ValueError("Strike outside computed grid.")

        return self.call_price_spline.derivative(2)(k)
    
    def call_price(self, K):
        """Call price in original, unshifted strike coordinates."""
        K = np.asarray(K, dtype=float)
        k = K + self.shift

        if not hasattr(self, "call_price_spline"):
            self.solve_spline_system()

        if np.any(k < self.k_grid[0]) or np.any(k > self.k_grid[-1]):
            raise ValueError("Strike outside computed grid.")

        return self.call_price_spline(k)


    def terminal_density_grid(self, n_strikes=200, k_min=0.0, k_max=None):
        """Return density in original, unshifted coordinates."""

        k_grid, _ = self.solve_spline_system(
            n_strikes=n_strikes,
            k_min=k_min,
            k_max=k_max
        )

        density = np.asarray(self.density(k_grid), dtype=float)

        # Shift back only the coordinate, not the density values.
        return k_grid - self.shift, density



class ZABRAnalytic(StochasticVolAnalytic):
    """Call-price-spline density approximation for the gamma=1 ZABR case.

    The current transformed-coordinate equations use lognormal volatility
    dynamics and therefore match the Monte Carlo model directly only when
    gamma=1 (the SABR case). The shift is handled by translating both the
    initial forward and strike into the shifted coordinate.
    """
            
    def __init__(self, params):
        super().__init__(params)

        self.gamma = float(params.get("gamma", 1.0))

        if not np.isclose(self.gamma, 1.0):
            raise NotImplementedError(
                "Currently only gamma=1 is supported."
            )

        if (
            not np.isclose(float(params.get("theta", 0.0)), 0.0)
            or not np.isclose(float(params.get("kappa", 0.0)), 0.0)
        ):
            raise NotImplementedError(
                "Mean reversion is not supported."
            )

        self.beta = float(params["beta"])

        if not 0.0 <= self.beta < 1.0:
            raise ValueError("Require 0 <= beta < 1.")

    def price(self, K, option_type="call"):
        """Return a call or put price in the original, unshifted coordinates."""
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

    def implied_vol(
        self,
        K,
        option_type=None,
        market_price=None,
        tol=1e-6,
        max_iter=100,
    ):
        """Invert the Bachelier (normal) price for this model's option price.

        By default, the OTM option is selected from the strike relative to the
        original forward. Pass ``option_type`` to request a call or put
        explicitly, or ``market_price`` to invert an externally supplied
        option price.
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

        def expected_price(sigma):
            if sigma <= 0:
                if option_type == "call":
                    return max(forward - K, 0.0)
                return max(K - forward, 0.0)

            std = sigma * math.sqrt(self.T)
            z = (forward - K) / std
            pdf = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
            cdf = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
            if option_type == "call":
                return (forward - K) * cdf + std * pdf
            return (K - forward) * (1.0 - cdf) + std * pdf

        intrinsic = expected_price(0.0)
        if market_price < intrinsic - tol:
            return np.nan
        if market_price <= intrinsic + 1e-12:
            return 0.0

        low = 1e-12
        high = 1.0
        while expected_price(high) < market_price and high < 1e3:
            high *= 2.0
        if expected_price(high) < market_price:
            return np.nan

        for _ in range(max_iter):
            mid = 0.5 * (low + high)
            model_price = expected_price(mid)
            if abs(model_price - market_price) < tol:
                return mid
            if model_price < market_price:
                low = mid
            else:
                high = mid

        return 0.5 * (low + high)

    def sigma(self, k):
        k = np.asarray(k, dtype=float)
        if np.any(k < 0):
            raise ValueError("Shifted strikes must be nonnegative.")
        return np.power(k, self.beta)

    def integral1OverSigma(self, a, b):
        a = float(a)
        b = float(b)
        if a < 0 or b < 0:
            raise ValueError("Shifted strikes must be nonnegative.")
        exponent = 1.0 - self.beta
        return (b**exponent - a**exponent) / exponent

     
    def k_from_y(self, y, k_min=0.0, k_max=None):
        """Closed-form inversion with floating-point tolerance."""

        p = 1.0 - self.beta
        y = np.asarray(y, dtype=float)

        term1 = self.S0**p
        term2 = self.alpha0 * p * y

        base = term1 - term2

        # Relative numerical tolerance
        scale = np.maximum(np.abs(term1), np.abs(term2))
        tol = 64 * np.finfo(float).eps * scale

        if np.any(base < -tol):
            raise ValueError(
                "Target y is genuinely outside the nonnegative "
                "strike domain."
            )

        # Clip only floating-point-level negative values
        base = np.maximum(base, 0.0)

        k = base**(1.0 / p)

        return float(k) if k.ndim == 0 else k

