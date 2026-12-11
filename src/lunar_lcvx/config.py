from dataclasses import dataclass

import numpy as np

G0 = 9.80665  # [m/s^2]


@dataclass(frozen=True)
class Vehicle:
    dry_mass: float  # [kg]
    min_thrust: float  # [N]
    max_thrust: float  # [N]
    specific_impulse: float  # [s]

    @property
    def alpha(self) -> float:
        """[s/m]"""
        return 1.0 / (self.specific_impulse * G0)


@dataclass(frozen=True)
class Environment:
    latitude_deg: float
    surface_gravity: float  # [m/s^2]
    rotation_rate: float  # [rad/s]
    glide_slope_deg: float

    @property
    def gravity(self) -> np.ndarray:
        return np.array([-self.surface_gravity, 0.0, 0.0])

    @property
    def omega(self) -> np.ndarray:
        lat = np.radians(self.latitude_deg)
        return self.rotation_rate * np.array([np.sin(lat), 0.0, np.cos(lat)])


@dataclass(frozen=True)
class VehicleState:
    position: np.ndarray  # [m]
    velocity: np.ndarray  # [m/s]
    mass: float  # [kg]


PAPER_VEHICLE = Vehicle(
    dry_mass=1700.0,
    min_thrust=4800.0,
    max_thrust=19200.0,
    specific_impulse=203.94324259558564,
)
MOON = Environment(
    latitude_deg=0.0,
    surface_gravity=1.62422,
    rotation_rate=2.6617e-6,
    glide_slope_deg=30.0,
)
MARS = Environment(
    latitude_deg=20.92,
    surface_gravity=3.71,
    rotation_rate=7.0870e-5,
    glide_slope_deg=30.0,
)
