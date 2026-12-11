from dataclasses import replace
from functools import cache

import numpy as np

from lunar_lcvx.config import MARS, MOON, PAPER_VEHICLE, VehicleState
from lunar_lcvx.lcvx import optimal_tf, slack_onset, solve
from lunar_lcvx.replay import replay

START = VehicleState(
    position=np.array([2400.0, 450.0, -330.0]),
    velocity=np.array([-10.0, -40.0, 10.0]),
    mass=2000.0,
)
VEHICLE = PAPER_VEHICLE
BODIES = {"Moon": MOON, "Mars": MARS}
TAUS = np.arange(1.0, 2.5 + 1e-9, 0.05)
# [m/s^2]
GRAVITIES = np.unique(np.round(np.r_[np.linspace(1.0, 3.8, 29), np.linspace(2.2, 2.45, 6)], 4))
CONVERGENCE_N = (25, 50, 100)


@cache
def tf_star(body: str) -> float:
    """[s]"""
    sol = optimal_tf(VEHICLE, BODIES[body], START)
    if sol is None:
        raise RuntimeError(f"no feasible tf for {body}")
    return sol.tf


def solve_at(body: str, tau: float):
    return solve(tau * tf_star(body), VEHICLE, BODIES[body], START)


@cache
def sweep(body: str) -> list:
    return [solve_at(body, tau) for tau in TAUS]


def touchdown(body: str, sol) -> tuple[float, float, float]:
    """miss [m], speed [m/s], fuel [kg]"""
    r, v, m = replay(sol, VEHICLE, BODIES[body])
    return float(np.linalg.norm(r[:, -1])), float(np.linalg.norm(v[:, -1])), float(m[0] - m[-1])


@cache
def moon_onset() -> float:
    return slack_onset(VEHICLE, MOON, START, tf_star("Moon"))[0]


def gravity_sweep() -> tuple[np.ndarray, np.ndarray]:
    onsets, tau_maxes = [], []
    for g in GRAVITIES:
        env = replace(MOON, surface_gravity=g)
        onset, tau_max = slack_onset(VEHICLE, env, START, optimal_tf(VEHICLE, env, START).tf)
        onsets.append(np.nan if onset is None else onset)
        tau_maxes.append(tau_max)
    return np.array(onsets), np.array(tau_maxes)


def convergence() -> list[tuple]:
    rows = []
    for body, env in BODIES.items():
        for N in CONVERGENCE_N:
            sol = optimal_tf(VEHICLE, env, START, N=N)
            onset, tau_max = slack_onset(VEHICLE, env, START, sol.tf, N=N)
            rows.append((body, N, sol.tf, sol.fuel, onset, tau_max))
    return rows


def main() -> None:
    assert touchdown("Moon", solve_at("Moon", 1.0))[0] < 1.0, "replay disagrees with planner"
    for body in BODIES:
        print(f"\n{body}, tf_star = {tf_star(body):.2f} s")
        print(
            f"{'tau':>5} {'fuel [kg]':>10} {'max slack':>10} {'phantom [kg]':>13} {'floor viol':>11} {'miss [m]':>9} {'speed [m/s]':>11} {'sim fuel [kg]':>13}"
        )
        for tau, sol in zip(TAUS, sweep(body), strict=True):
            if sol is None:
                print(f"{tau:5.2f}  infeasible")
                continue
            miss, speed, sim_fuel = touchdown(body, sol)
            print(
                f"{tau:5.2f} {sol.fuel:10.2f} {sol.slack.max():10.2e} {sol.phantom_fuel:13.2f}"
                f" {sol.floor_violation:11.2e} {miss:9.2e} {speed:11.2f} {sim_fuel:13.2f}"
            )

    print(f"\nMoon slack onset tau = {moon_onset():.3f}")

    print(f"\n{'body':<5} {'N':>4} {'tf* [s]':>8} {'fuel [kg]':>10} {'onset':>6} {'tau_max':>8}")
    for body, N, tf, fuel, onset, tau_max in convergence():
        on = "--" if onset is None else f"{onset:.2f}"
        print(f"{body:<5} {N:>4} {tf:8.2f} {fuel:10.2f} {on:>6} {tau_max:8.2f}")

    print(f"\n{'g [m/s^2]':>9} {'onset':>6} {'tau_max':>8}")
    for g, onset, tau_max in zip(GRAVITIES, *gravity_sweep(), strict=True):
        print(f"{g:9.3f} {onset:6.2f} {tau_max:8.2f}")


if __name__ == "__main__":
    main()
