from dataclasses import dataclass

import cvxpy as cp
import numpy as np
from scipy.optimize import minimize_scalar

from lunar_lcvx.config import Environment, Vehicle, VehicleState
from lunar_lcvx.dynamics import zoh_matrices

MAX_SPEED = 90.0  # [m/s]


@dataclass(frozen=True)
class Solution:
    tf: float  # [s]
    alpha: float  # [s/m]
    rho_1: float  # [N]
    rho_2: float  # [N]
    t: np.ndarray  # [s] (N+1,)
    r: np.ndarray  # [m] (3, N+1)
    v: np.ndarray  # [m/s] (3, N+1)
    z: np.ndarray  # [ln kg] (N+1,)
    u: np.ndarray  # [m/s^2] (3, N)
    sigma: np.ndarray  # [m/s^2] (N,)

    @property
    def N(self) -> int:
        return self.sigma.size

    @property
    def dt(self) -> float:
        return self.tf / self.N

    @property
    def m(self) -> np.ndarray:
        """[kg] (N+1,)"""
        return np.exp(self.z)

    @property
    def T(self) -> np.ndarray:
        """[N] (3, N)"""
        return self.m[:-1] * self.u

    @property
    def Gamma(self) -> np.ndarray:
        """[N] (N,)"""
        return self.m[:-1] * self.sigma

    @property
    def fuel(self) -> float:
        """[kg]"""
        return float(self.m[0] - self.m[-1])

    @property
    def slack(self) -> np.ndarray:
        """(N,)"""
        return 1.0 - np.linalg.norm(self.u, axis=0) / self.sigma

    @property
    def phantom_fuel(self) -> float:
        """[kg]"""
        return float(self.alpha * self.dt * (self.Gamma - np.linalg.norm(self.T, axis=0)).sum())

    @property
    def floor_violation(self) -> float:
        return float(max(0.0, (1.0 - np.linalg.norm(self.T, axis=0) / self.rho_1).max()))


def solve(
    tf: float,
    vehicle: Vehicle,
    env: Environment,
    initial: VehicleState,
    N: int = 50,
) -> Solution | None:
    dt = tf / N
    m_0, m_dry, alpha = initial.mass, vehicle.dry_mass, vehicle.alpha
    rho_1, rho_2 = vehicle.min_thrust, vehicle.max_thrust

    r = cp.Variable((3, N + 1))
    v = cp.Variable((3, N + 1))
    z = cp.Variable(N + 1)
    u = cp.Variable((3, N))
    sigma = cp.Variable(N)
    x = cp.vstack([r, v])
    Phi, Gam = zoh_matrices(env.omega, dt)

    t = np.arange(N + 1) * dt
    z_ref = np.log(np.maximum(m_0 - alpha * rho_2 * t, m_dry))
    z_max = np.log(np.maximum(m_0 - alpha * rho_1 * t, m_dry))
    dz = z[:N] - z_ref[:N]
    mu_1 = rho_1 * np.exp(-z_ref[:N])
    mu_2 = rho_2 * np.exp(-z_ref[:N])

    constraints = [
        r[:, 0] == initial.position,
        v[:, 0] == initial.velocity,
        z[0] == np.log(m_0),
        r[:, N] == 0,
        v[:, N] == 0,
        z[N] >= np.log(m_dry),
        x[:, 1:] == Phi @ x[:, :-1] + Gam @ (env.gravity[:, None] + u),
        z[1:] == z[:-1] - dt * alpha * sigma,
        cp.norm(u, 2, axis=0) <= sigma,
        sigma >= cp.multiply(mu_1, 1 - dz + cp.square(dz) / 2),
        sigma <= cp.multiply(mu_2, 1 - dz),
        z >= z_ref,
        z <= z_max,
        np.tan(np.radians(env.glide_slope_deg)) * cp.norm(r[1:], 2, axis=0) <= r[0],
        cp.norm(v, 2, axis=0) <= MAX_SPEED,
    ]

    problem = cp.Problem(cp.Minimize(dt * cp.sum(sigma)), constraints)
    try:
        problem.solve(solver=cp.CLARABEL)
    except cp.error.SolverError:
        return None
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        return None

    return Solution(
        tf=tf,
        alpha=alpha,
        rho_1=rho_1,
        rho_2=rho_2,
        t=t,
        r=r.value,
        v=v.value,
        z=z.value,
        u=u.value,
        sigma=sigma.value,
    )


def optimal_tf(
    vehicle: Vehicle,
    env: Environment,
    initial: VehicleState,
    N: int = 50,
    n_grid: int = 25,
    xatol: float = 0.01,
) -> Solution | None:
    fuel_mass = initial.mass - vehicle.dry_mass
    t_lo = fuel_mass * np.linalg.norm(initial.velocity) / vehicle.max_thrust
    t_hi = fuel_mass / (vehicle.alpha * vehicle.min_thrust)

    def fuel(tf: float) -> float:
        sol = solve(tf, vehicle, env, initial, N)
        return initial.mass if sol is None else sol.fuel

    grid = np.linspace(t_lo, t_hi, n_grid)
    costs = np.array([fuel(tf) for tf in grid])
    if np.all(costs >= initial.mass):
        return None
    i = int(np.argmin(costs))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, n_grid - 1)]
    res = minimize_scalar(fuel, bounds=(lo, hi), method="bounded", options={"xatol": xatol})
    return solve(float(res.x), vehicle, env, initial, N)


def slack_onset(
    vehicle: Vehicle,
    env: Environment,
    initial: VehicleState,
    tf_star: float,
    N: int = 50,
    step: float = 0.05,
    tol: float = 0.005,
    threshold: float = 1e-3,
) -> tuple[float | None, float]:

    def inexact(tau: float) -> bool | None:
        sol = solve(tau * tf_star, vehicle, env, initial, N)
        return None if sol is None else bool(sol.slack.max() > threshold)

    def bisect(lo: float, hi: float, is_hi) -> tuple[float, float]:
        while hi - lo > tol:
            mid = (lo + hi) / 2
            if is_hi(mid):
                hi = mid
            else:
                lo = mid
        return lo, hi

    grid_hit, tau_max, tau = None, 1.0, 1.0
    while (flag := inexact(tau)) is not None:
        tau_max = tau
        if flag and grid_hit is None:
            grid_hit = tau
        tau = round(tau + step, 10)
    tau_max, _ = bisect(tau_max, tau_max + step, lambda tau: inexact(tau) is None)
    if grid_hit is None:
        return None, tau_max
    if grid_hit - step < 1.0:
        return 1.0, tau_max
    _, onset = bisect(grid_hit - step, grid_hit, inexact)
    return onset, tau_max
