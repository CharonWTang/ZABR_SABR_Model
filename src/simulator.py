# the basic simulation for all forward models

import numpy as np
import torch
import math
from abc import ABCMeta, abstractmethod



class StochasticVolSim(metaclass=ABCMeta):

    def __init__(self, params):
        self.alpha0 = params['alpha0']
        self.S0 = params['S0']
        self.shift = params.get('shift', 0.0)
        self.rho = params['rho']
        self.theta = params.get('theta', 0.0)
        self.kappa = params.get('kappa', 0.0)
        self.T = params['T']
        self.X0 = self.S0 + self.shift
        if self.X0 <= 0:
            raise ValueError("S0 + shift must be positive.")
        self.Xt = None
        self.St = None
        self.alpha_t = None
        self.absorption_rate = None

    def run(self, dt=1e-4, n_paths=10**5, device='cpu'):
        T = self.T
        n_steps = int(T / dt)

        with torch.no_grad():

            X = torch.full(
                (n_paths,),
                self.X0,
                dtype=torch.float32,
                device=device
            )

            alpha = torch.full(
                (n_paths,),
                self.alpha0,
                dtype=torch.float32,
                device=device
            )

            alive = torch.ones(
                (n_paths,),
                dtype=torch.float32,
                device=device
            )

            sqrt_dt = dt ** 0.5
            sqrt_1mrho2 = (1 - self.rho**2) ** 0.5

            for _ in range(n_steps):

                dW1 = torch.randn(
                    n_paths,
                    device=device
                ) * sqrt_dt

                Z = torch.randn(
                    n_paths,
                    device=device
                ) * sqrt_dt

                dW2 = (
                    self.rho * dW1
                    + sqrt_1mrho2 * Z
                )

                X_old = X
                alpha_old = alpha

                X = (
                    X_old
                    + alpha_old
                    * self.F(X_old.clamp_min(1e-12))
                    * dW1
                )

                hit = (X <= 0.0).to(torch.float32)
                alive = alive * (1.0 - hit)
                X = torch.where(alive > 0, X, torch.zeros_like(X))

                alpha = (
                    alpha_old
                    + (self.theta - self.kappa * alpha_old) * dt
                    + alpha_old
                    * self.G(alpha_old)
                    * dW2
                )
                alpha = torch.nan_to_num(torch.clamp(alpha, min=1e-12), nan=1e-12, posinf=1e12, neginf=1e-12)

            self.Xt = torch.nan_to_num(X, nan=1e-12, posinf=1e12, neginf=1e-12)
            self.St = torch.nan_to_num(self.Xt - self.shift, nan=0.0, posinf=1e12, neginf=-1e12)
            self.alpha_t = alpha
            self.absorption_rate = float((alive == 0).float().mean().item())

        return self.St
    
    def getSt(self):
        # return the terminal asset price distribution
        return self.St

    def getAlpha(self):
        """Return the terminal volatility-factor distribution."""
        return self.alpha_t
        
    @abstractmethod
    def F(self, x):
        # sepcify F function as a function of x and params
        pass

    @abstractmethod
    def G(self, y):
        # sepcify G function as a function of x and params
        pass


class MonteCarloPricer:

    def __init__(self, simulator):
        self.simulator = simulator

    def f_x (self, x):
        # Estimate the PDF of terminal asset prices using Gaussian KDE
        # by default we simulate paths with the same defaults as `price()`.
        if self.simulator.St is None:
            raise ValueError("Simulator has not been run. Please call `run()` first.")
        St = self.simulator.St
        # ensure numpy array
        if hasattr(St, 'cpu'):
            data = St.cpu().numpy()
        else:
            data = np.asarray(St)
        x_arr = np.atleast_1d(x).astype(float)
        n = data.size
        if n <= 1:
            # insufficient data: return zeros
            pdf_vals = np.zeros_like(x_arr, dtype=float)
            return float(pdf_vals[0]) if np.isscalar(x) else pdf_vals

        std = data.std(ddof=1)
        # Silverman's rule-of-thumb for bandwidth
        if std <= 0:
            bw = 1e-6
        else:
            bw = 1.06 * std * n ** (-1.0 / 5.0)

        const = 1.0 / (n * bw * math.sqrt(2.0 * math.pi))
        diffs = (x_arr[:, None] - data[None, :]) / bw
        kern = np.exp(-0.5 * diffs ** 2)
        pdf_vals = const * kern.sum(axis=1)

        return float(pdf_vals[0]) if np.isscalar(x) else pdf_vals
    
    def payoffs(self, K, CallorPut=None):
        # Run the simulator to obtain terminal asset paths, then compute the OTM payoff.

        St = self.simulator.St
        if hasattr(St, 'cpu'):
            St = St.cpu().numpy()
        else:
            St = np.asarray(St)
        if K >= self.simulator.S0:
            payoff = np.maximum(St - K, 0)
        else:
            payoff = np.maximum(K - St, 0)
        return float(payoff.mean())
    
    def implied_vol(self, K, CallorPut=None, market_payoffs=None, tol=1e-6, max_iter=100):
        # Invert a Bachelier-style expected payoff for the OTM option only.
        if self.simulator.St is None:
            raise ValueError("Simulator has not been run. Please call `run()` first.")

        option_type = 'call' if K >= self.simulator.S0 else 'put'

        if market_payoffs is None:
            market_payoffs = self.payoffs(K)

        St = self.simulator.St
        if hasattr(St, 'cpu'):
            St = St.cpu().numpy()
        else:
            St = np.asarray(St)

        F0 = self.simulator.S0
        T = self.simulator.T

        def std_norm_pdf(x):
            return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)

        def std_norm_cdf(x):
            return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

        def expected_payoff(sigma):
            if sigma <= 0:
                if option_type == 'call':
                    return max(F0 - K, 0.0)
                return max(K - F0, 0.0)

            vol_T = sigma * math.sqrt(T)
            z = (F0 - K) / vol_T
            phi = std_norm_pdf(z)
            Phi = std_norm_cdf(z)

            if option_type == 'call':
                return (F0 - K) * Phi + vol_T * phi
            return (K - F0) * (1.0 - Phi) + vol_T * phi

        intrinsic = expected_payoff(0.0)
        if market_payoffs <= intrinsic + 1e-12:
            return 0.0

        low = 1e-12
        high = 1.0
        while expected_payoff(high) < market_payoffs and high < 1e3:
            high *= 2.0

        for _ in range(max_iter):
            mid = 0.5 * (low + high)
            model_payoff = expected_payoff(mid)
            if abs(model_payoff - market_payoffs) < tol:
                return mid
            if model_payoff < market_payoffs:
                low = mid
            else:
                high = mid

        return 0.5 * (low + high)


class SABRSim(StochasticVolSim): 
    def __init__(self, params):
        super().__init__(params)
        # SABR parameters theta and kappa expected in params
        self.theta = 0.0
        self.kappa = 0.0
        self.beta = params['beta']
        self.nu = params['nu']

    def F(self, x):
        return torch.clamp(x, min=1e-12) ** self.beta

    def G(self, y):
        return self.nu

class SABRwithBchange(StochasticVolSim):
    def __init__(self, params):
        super().__init__(params)
        self.betalow = params['betalow']
        self.betahigh = params['betahigh']
        self.Fstar = params['Fstar']
        self.nu = params['nu']
        self.gamma = params['gamma']

    def F(self, x):
        x_clamped = torch.clamp(x, min=1e-12)
        mask = (x - self.shift) < self.Fstar
        low = x_clamped ** self.betalow
        high = x_clamped ** self.betahigh
        return torch.where(mask, low, high)

    def G(self, y):
        return self.nu

class ZABRSim(StochasticVolSim):

    def __init__(self, params):
        super().__init__(params)
        self.beta = params['beta']
        self.nu = params['nu']
        self.gamma = params['gamma']

    def F(self, x):
        return torch.clamp(x, min=1e-12) ** self.beta

    def G(self, y):
        return self.nu * torch.clamp(y, min=1e-12) ** (self.gamma - 1)

class ZABRwithBchange(StochasticVolSim):
    def __init__(self, params):
        super().__init__(params)
        self.betalow = params['betalow']
        self.betahigh = params['betahigh']
        self.Fstar = params['Fstar']
        self.nu = params['nu']
        self.gamma = params['gamma']

    def F(self, x):
        x_clamped = torch.clamp(x, min=1e-12)
        mask = (x - self.shift) < self.Fstar
        low = x_clamped ** self.betalow
        high = x_clamped ** self.betahigh
        return torch.where(mask, low, high)

    def G(self, y):
        return self.nu * torch.clamp(y, min=1e-12) ** (self.gamma - 1)


class MrSABRSim(StochasticVolSim):

    def __init__(self, params):
        super().__init__(params)
        self.beta = params['beta']
        self.nu = params['nu']

    def F(self, x):
        return torch.clamp(x, min=1e-12) ** self.beta

    def G(self, y):
        return self.nu




    