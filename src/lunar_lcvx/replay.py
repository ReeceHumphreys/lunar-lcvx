import numpy as np

from lunar_lcvx.config import Environment, Vehicle
from lunar_lcvx.dynamics import zoh_matrices
from lunar_lcvx.lcvx import Solution


def replay(
    solution: Solution, vehicle: Vehicle, env: Environment
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """r [m] (3, N+1), v [m/s] (3, N+1), m [kg] (N+1,)"""
    mag = np.linalg.norm(solution.T, axis=0)
    if np.any(mag < 1e-9):
        raise ValueError("zero commanded thrust: direction undefined, cannot clamp")
    T = solution.T / mag * np.clip(mag, vehicle.min_thrust, vehicle.max_thrust)

    Phi, Gam = zoh_matrices(env.omega, solution.dt)
    x = np.empty((6, solution.N + 1))
    m = np.empty(solution.N + 1)
    x[:, 0] = np.r_[solution.r[:, 0], solution.v[:, 0]]
    m[0] = solution.m[0]
    for k in range(solution.N):
        x[:, k + 1] = Phi @ x[:, k] + Gam @ (env.gravity + T[:, k] / m[k])
        m[k + 1] = m[k] - vehicle.alpha * np.linalg.norm(T[:, k]) * solution.dt
    return x[:3], x[3:], m
