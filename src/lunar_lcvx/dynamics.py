import numpy as np
from scipy.linalg import expm


def skew(w) -> np.ndarray:
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])


def dynamics_matrices(omega) -> tuple[np.ndarray, np.ndarray]:
    S = skew(omega)
    A = np.block([[np.zeros((3, 3)), np.eye(3)], [-S @ S, -2 * S]])
    B = np.vstack([np.zeros((3, 3)), np.eye(3)])
    return A, B


def zoh_matrices(omega, dt: float) -> tuple[np.ndarray, np.ndarray]:
    A, B = dynamics_matrices(omega)
    M = np.zeros((9, 9))
    M[:6, :6], M[:6, 6:] = A, B
    E = expm(M * dt)
    return E[:6, :6], E[:6, 6:]
