"""International Standard Atmosphere (ISA), 0-20 km.

Two layers are modelled, following ICAO Doc 7488 / ISO 2533:

* Troposphere, 0-11 km: temperature falls linearly with the standard
  lapse rate ``L = -6.5 K/km`` from 288.15 K at sea level to 216.65 K
  at the tropopause.
* Lower stratosphere, 11-20 km: isothermal at 216.65 K.

Pressure follows from hydrostatic equilibrium ``dp = -rho g dh`` combined
with the ideal-gas law ``p = rho R T``; density then follows from the gas
law in both layers, which guarantees continuity at the tropopause.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# --- ISA sea-level / defining constants (ICAO Doc 7488, ISO 2533) ---
T0 = 288.15          # sea-level temperature [K]
P0 = 101325.0        # sea-level pressure [Pa]
RHO0 = 1.225         # sea-level density [kg/m^3]
R_GAS = 287.05       # specific gas constant of dry air [J/(kg K)]
G = 9.80665          # standard gravity [m/s^2]
LAPSE_RATE = -0.0065  # tropospheric lapse rate [K/m] (-6.5 K/km)
TROPOPAUSE_M = 11000.0
T_TROPOPAUSE = 216.65  # K, = T0 + LAPSE_RATE * 11000
MAX_ALTITUDE_M = 20000.0
GAMMA = 1.4          # ratio of specific heats of air [-]


@dataclass(frozen=True)
class AtmosphereState:
    """Atmospheric state at one altitude (SI units throughout)."""

    altitude_m: float
    temperature_k: float
    pressure_pa: float
    density_kg_m3: float

    @property
    def speed_of_sound_m_s(self) -> float:
        """Speed of sound a = sqrt(gamma R T) [m/s]."""
        return math.sqrt(GAMMA * R_GAS * self.temperature_k)

    @property
    def density_ratio(self) -> float:
        """sigma = rho / rho0 [-]."""
        return self.density_kg_m3 / RHO0

    @property
    def pressure_ratio(self) -> float:
        """delta = p / p0 [-]."""
        return self.pressure_pa / P0

    @property
    def temperature_ratio(self) -> float:
        """theta = T / T0 [-]."""
        return self.temperature_k / T0


def _check_altitude(altitude_m: float) -> None:
    if not 0.0 <= altitude_m <= MAX_ALTITUDE_M:
        raise ValueError(
            f"altitude {altitude_m} m outside modelled ISA range "
            f"0-{MAX_ALTITUDE_M:.0f} m"
        )


def temperature(altitude_m: float) -> float:
    """ISA temperature [K] at geometric altitude ``altitude_m`` [m]."""
    _check_altitude(altitude_m)
    if altitude_m <= TROPOPAUSE_M:
        return T0 + LAPSE_RATE * altitude_m
    return T_TROPOPAUSE


def _tropopause_pressure() -> float:
    """Pressure at 11 km from the tropospheric (lapse-rate) relation."""
    return P0 * (T_TROPOPAUSE / T0) ** (-G / (R_GAS * LAPSE_RATE))


def pressure(altitude_m: float) -> float:
    """ISA pressure [Pa].

    Troposphere (gradient layer)::

        p = p0 (T/T0)^(-g/(R L))

    Stratosphere (isothermal layer)::

        p = p_11 exp(-g (h - 11000) / (R T_11))
    """
    _check_altitude(altitude_m)
    if altitude_m <= TROPOPAUSE_M:
        t = T0 + LAPSE_RATE * altitude_m
        return P0 * (t / T0) ** (-G / (R_GAS * LAPSE_RATE))
    p11 = _tropopause_pressure()
    return p11 * math.exp(
        -G * (altitude_m - TROPOPAUSE_M) / (R_GAS * T_TROPOPAUSE)
    )


def density(altitude_m: float) -> float:
    """ISA density [kg/m^3] from the ideal-gas law rho = p / (R T)."""
    _check_altitude(altitude_m)
    return pressure(altitude_m) / (R_GAS * temperature(altitude_m))


def atmosphere(altitude_m: float) -> AtmosphereState:
    """Full ISA state at ``altitude_m`` metres."""
    _check_altitude(altitude_m)
    t = temperature(altitude_m)
    p = pressure(altitude_m)
    return AtmosphereState(
        altitude_m=float(altitude_m),
        temperature_k=t,
        pressure_pa=p,
        density_kg_m3=p / (R_GAS * t),
    )


def mach_number(speed_m_s: float, altitude_m: float) -> float:
    """Mach number M = V / a at the given altitude."""
    if speed_m_s < 0:
        raise ValueError("speed must be non-negative")
    return speed_m_s / atmosphere(altitude_m).speed_of_sound_m_s


def equivalent_airspeed(true_airspeed_m_s: float, altitude_m: float) -> float:
    """Equivalent airspeed V_e = V sqrt(rho/rho0) [m/s] (incompressible)."""
    return true_airspeed_m_s * math.sqrt(density(altitude_m) / RHO0)


def true_airspeed(equivalent_airspeed_m_s: float, altitude_m: float) -> float:
    """True airspeed from equivalent airspeed [m/s] (incompressible)."""
    return equivalent_airspeed_m_s / math.sqrt(density(altitude_m) / RHO0)
