from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from lunar_lcvx import results as R
from lunar_lcvx.replay import replay

OUT = Path("figures")
PROFILE_TAUS = (1.0, 1.5, 2.0)


def thrust_profiles() -> Figure:
    fig, axes = plt.subplots(2, 3, figsize=(10, 5), sharex=True, sharey=True, layout="constrained")
    for row, body in zip(axes, R.BODIES, strict=True):
        for ax, tau in zip(row, PROFILE_TAUS, strict=True):
            ax.set_title(f"{body}, tau = {tau}")
            sol = R.solve_at(body, tau)
            if sol is None:
                ax.text(0.5, 0.5, "infeasible", transform=ax.transAxes, ha="center")
                continue
            ax.axhline(sol.rho_1 / 1e3, color="grey", lw=0.8)
            ax.axhline(sol.rho_2 / 1e3, color="grey", lw=0.8)
            t = sol.t / sol.tf
            ax.stairs(np.linalg.norm(sol.T, axis=0) / 1e3, t, baseline=None, label="|T|")
            ax.stairs(sol.Gamma / 1e3, t, baseline=None, ls="--", label="Gamma")
    for ax in axes[:, 0]:
        ax.set_ylabel("thrust [kN]")
    for ax in axes[-1]:
        ax.set_xlabel("t / tf")
    axes[0, 0].legend()
    return fig


def tau_sweep() -> Figure:
    fig, (ax_fuel, ax_ph, ax_miss) = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
    for body in R.BODIES:
        sols = R.sweep(body)
        ok = [i for i, sol in enumerate(sols) if sol is not None]
        taus = R.TAUS[ok]
        ax_fuel.plot(taus, [sols[i].fuel for i in ok], "o-", ms=3, label=body)
        ax_ph.plot(taus, [sols[i].phantom_fuel for i in ok], "o-", ms=3, label=body)
        ax_miss.plot(taus, [R.touchdown(body, sols[i])[0] for i in ok], "o-", ms=3, label=body)
    ax_fuel.axhline(R.START.mass - R.VEHICLE.dry_mass, color="grey", lw=0.8, label="fuel capacity")
    ax_fuel.set_ylabel("fuel [kg]")
    ax_ph.set_ylabel("phantom fuel [kg]")
    ax_miss.set(ylabel="miss distance [m]", yscale="log")
    for ax in (ax_fuel, ax_ph, ax_miss):
        ax.axvline(R.moon_onset(), color="grey", ls=":", label="Moon slack onset")
        ax.set_xlabel("tau = tf / tf*")
        ax.legend()
    return fig


def replay_altitude() -> Figure:
    fig, ax = plt.subplots(figsize=(5, 3.5), layout="constrained")
    for tau in (1.5, 2.0):
        sol = R.solve_at("Moon", tau)
        r, _, _ = replay(sol, R.VEHICLE, R.MOON)
        t = sol.t / sol.tf
        (line,) = ax.plot(t, sol.r[0] / 1e3, "--", label=f"tau = {tau}, planned")
        ax.plot(t, r[0] / 1e3, color=line.get_color(), label=f"tau = {tau}, flown")
    ax.set(xlabel="t / tf", ylabel="altitude [km]", ylim=(0, None))
    ax.legend()
    return fig


def gravity_sweep() -> Figure:
    onsets, tau_maxes = R.gravity_sweep()
    fig, ax = plt.subplots(figsize=(5, 3.5), layout="constrained")
    ax.plot(R.GRAVITIES, onsets, "o-", ms=3, label="slack onset")
    ax.plot(R.GRAVITIES, tau_maxes, "o-", ms=3, label="tau_max (fuel)")
    for body, env in R.BODIES.items():
        g = env.surface_gravity
        ax.axvline(g, color="grey", ls=":")
        ax.text(g, 1.01, body, transform=ax.get_xaxis_transform(), ha="center")
    ax.set(xlabel="surface gravity [m/s^2]", ylabel="tau = tf / tf*")
    ax.legend()
    return fig


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for make in (thrust_profiles, tau_sweep, replay_altitude, gravity_sweep):
        make().savefig(OUT / f"{make.__name__}.pdf")


if __name__ == "__main__":
    main()
