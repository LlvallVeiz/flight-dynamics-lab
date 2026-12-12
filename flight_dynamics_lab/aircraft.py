"""Aircraft model and parabolic drag polar.

The drag polar is the classical parabolic model

    CD = CD0 + k CL^2,        k = 1 / (pi AR e)

where ``CD0`` is the zero-lift (parasite) drag coefficient, ``AR`` the
wing aspect ratio and ``e`` the Oswald efficiency factor.  This is the
standard textbook model (e.g. Anderson, *Introduction to Flight*;
Abbott & von Doenhoff for the underlying airfoil data).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .atmosphere import G, RHO0


@dataclass
class Aircraft:
    """Point-mass aircraft description (SI units).

    Give either ``span_m`` (aspect ratio is derived as b^2/S) or
    ``aspect_ratio`` directly.  ``max_thrust_n`` is used for jet-style
    (thrust-limited) calculations and ``max_power_w`` together with
    ``prop_efficiency`` for propeller (power-limited) ones; an aircraft
    may carry either or both.
    """

    mass_kg: float
    wing_area_m2: float
    cd0: float
    oswald_e: float
    cl_max: float
    span_m: float | None = None
    aspect_ratio: float | None = None
    max_thrust_n: float | None = None
    max_power_w: float | None = None
    prop_efficiency: float = 0.80
    name: str = "aircraft"

    def __post_init__(self) -> None:
        if self.mass_kg <= 0:
            raise ValueError("mass_kg must be positive")
        if self.wing_area_m2 <= 0:
            raise ValueError("wing_area_m2 must be positive")
        if self.cd0 <= 0:
            raise ValueError("cd0 must be positive")
        if not 0.0 < self.oswald_e <= 1.0:
            raise ValueError("oswald_e must be in (0, 1]")
        if self.cl_max <= 0:
            raise ValueError("cl_max must be positive")
        if self.span_m is None and self.aspect_ratio is None:
            raise ValueError("give either span_m or aspect_ratio")
        if self.span_m is not None and self.span_m <= 0:
            raise ValueError("span_m must be positive")
        if self.aspect_ratio is not None and self.aspect_ratio <= 0:
            raise ValueError("aspect_ratio must be positive")
        if not 0.0 < self.prop_efficiency <= 1.0:
            raise ValueError("prop_efficiency must be in (0, 1]")

    # -- geometry / weights -------------------------------------------------
    @property
    def ar(self) -> float:
        """Wing aspect ratio AR = b^2 / S [-]."""
        if self.aspect_ratio is not None:
            return self.aspect_ratio
        assert self.span_m is not None  # enforced in __post_init__
        return self.span_m**2 / self.wing_area_m2

    @property
    def span(self) -> float:
        """Wing span b = sqrt(AR S) [m]."""
        if self.span_m is not None:
            return self.span_m
        return math.sqrt(self.ar * self.wing_area_m2)

    @property
    def weight_n(self) -> float:
        """Weight W = m g [N]."""
        return self.mass_kg * G

    @property
    def wing_loading_n_m2(self) -> float:
        """Wing loading W/S [N/m^2]."""
        return self.weight_n / self.wing_area_m2

    @property
    def induced_factor_k(self) -> float:
        """Induced-drag factor k = 1 / (pi AR e) [-]."""
        return 1.0 / (math.pi * self.ar * self.oswald_e)

    # -- aerodynamics -------------------------------------------------------
    def drag_coefficient(self, cl: float) -> float:
        """CD = CD0 + k CL^2 [-]."""
        return self.cd0 + self.induced_factor_k * cl**2

    @staticmethod
    def dynamic_pressure(speed_m_s: float, density_kg_m3: float) -> float:
        """q = 1/2 rho V^2 [Pa]."""
        return 0.5 * density_kg_m3 * speed_m_s**2

    def lift(self, cl: float, speed_m_s: float, density_kg_m3: float) -> float:
        """Lift L = q S CL [N]."""
        return self.dynamic_pressure(speed_m_s, density_kg_m3) * self.wing_area_m2 * cl

    def drag(self, cl: float, speed_m_s: float, density_kg_m3: float) -> float:
        """Drag D = q S CD [N]."""
        return (
            self.dynamic_pressure(speed_m_s, density_kg_m3)
            * self.wing_area_m2
            * self.drag_coefficient(cl)
        )

    def cl_for_level_flight(
        self, speed_m_s: float, density_kg_m3: float = RHO0, load_factor: float = 1.0
    ) -> float:
        """CL needed so lift balances ``load_factor`` times weight.

        CL = 2 n W / (rho V^2 S).
        """
        if speed_m_s <= 0:
            raise ValueError("speed must be positive")
        return (
            2.0 * load_factor * self.weight_n
            / (density_kg_m3 * speed_m_s**2 * self.wing_area_m2)
        )

    def drag_level_flight(
        self, speed_m_s: float, density_kg_m3: float = RHO0, load_factor: float = 1.0
    ) -> float:
        """Drag [N] in steady flight at the given speed / load factor."""
        cl = self.cl_for_level_flight(speed_m_s, density_kg_m3, load_factor)
        return self.drag(cl, speed_m_s, density_kg_m3)

    def lift_to_drag(self, cl: float) -> float:
        """Lift-to-drag ratio L/D = CL / CD at the given CL [-]."""
        return cl / self.drag_coefficient(cl)

    def stall_speed(
        self, density_kg_m3: float = RHO0, load_factor: float = 1.0
    ) -> float:
        """Stall speed Vs = sqrt(2 n W / (rho S CLmax)) [m/s]."""
        if density_kg_m3 <= 0:
            raise ValueError("density must be positive")
        return math.sqrt(
            2.0 * load_factor * self.weight_n
            / (density_kg_m3 * self.wing_area_m2 * self.cl_max)
        )


def demo_aircraft() -> Aircraft:
    """A Cessna-172-class light aeroplane with textbook-typical values.

    Mass 1043 kg, wing area 16.2 m^2 (174 ft^2), span 11.0 m and
    119 kW (160 hp) shaft power are published C172-class figures;
    CD0 = 0.037, e = 0.80 and CLmax = 1.6 are representative textbook
    values for the type (Anderson, *Introduction to Flight*), not
    certified flight-manual data.  The resulting sea-level stall speed
    (~25 m/s, ~49 kt) matches the type's published ~48 kt.
    """
    return Aircraft(
        name="C172-class demo",
        mass_kg=1043.0,
        wing_area_m2=16.2,
        span_m=11.0,
        cd0=0.037,
        oswald_e=0.80,
        cl_max=1.6,
        max_power_w=119_000.0,
        prop_efficiency=0.80,
    )
