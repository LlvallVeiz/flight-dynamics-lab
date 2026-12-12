"""Longitudinal static stability and approximate longitudinal modes.

Positions along the fuselage are expressed as fractions of the mean
aerodynamic chord (MAC), positive aft, e.g. ``h_cg = 0.25`` means the
centre of gravity sits at 25% MAC.  The (stick-fixed) neutral point is

    h_n = h_ac,w + V_H (a_t / a_w) (1 - d_eps/d_alpha)

where ``h_ac,w`` is the wing-body aerodynamic centre, ``V_H`` the tail
volume coefficient, ``a_w``/``a_t`` the wing/tail lift-curve slopes
[per rad] and ``d_eps/d_alpha`` the downwash gradient at the tail.
The static margin ``h_n - h_cg`` must be positive for static stability
(typically 0.05-0.15 for light aircraft).  See Etkin & Reid,
*Dynamics of Flight*, and Phillips, *Mechanics of Flight*.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .atmosphere import G


def lift_curve_slope(aspect_ratio: float) -> float:
    """Finite-wing lift-curve slope a = 2 pi AR / (AR + 2) [per rad].

    Prandtl lifting-line result for an unswept wing with elliptical
    loading (section slope a0 = 2 pi); a good first estimate.
    """
    if aspect_ratio <= 0:
        raise ValueError("aspect_ratio must be positive")
    return 2.0 * math.pi * aspect_ratio / (aspect_ratio + 2.0)


def tail_volume_coefficient(
    tail_area_m2: float, tail_arm_m: float, wing_area_m2: float, mac_m: float
) -> float:
    """Tail volume coefficient V_H = S_t l_t / (S c_bar) [-].

    Typical values: 0.4-0.7 for light aircraft, ~1.0 for airliners.
    """
    if min(tail_area_m2, tail_arm_m, wing_area_m2, mac_m) <= 0:
        raise ValueError("areas, arm and MAC must be positive")
    return tail_area_m2 * tail_arm_m / (wing_area_m2 * mac_m)


def neutral_point(
    wing_ac_mac: float,
    tail_volume: float,
    wing_lift_slope: float,
    tail_lift_slope: float,
    downwash_gradient: float = 0.35,
) -> float:
    """Neutral point h_n [fraction of MAC].

    ``downwash_gradient`` d_eps/d_alpha is typically 0.3-0.5 for a
    conventional aft tail.
    """
    if wing_lift_slope <= 0 or tail_lift_slope <= 0:
        raise ValueError("lift-curve slopes must be positive")
    if not 0.0 <= downwash_gradient < 1.0:
        raise ValueError("downwash_gradient must be in [0, 1)")
    return wing_ac_mac + tail_volume * (tail_lift_slope / wing_lift_slope) * (
        1.0 - downwash_gradient
    )


def static_margin(neutral_point_mac: float, cg_mac: float) -> float:
    """Static margin SM = h_n - h_cg [fraction of MAC]; > 0 is stable."""
    return neutral_point_mac - cg_mac


def is_statically_stable(neutral_point_mac: float, cg_mac: float) -> bool:
    return static_margin(neutral_point_mac, cg_mac) > 0.0


def cm_alpha(wing_lift_slope: float, static_margin_mac: float) -> float:
    """Pitching-moment slope Cm_alpha ~= -a_w * SM [per rad].

    Negative (restoring) when the static margin is positive.
    """
    return -wing_lift_slope * static_margin_mac


@dataclass(frozen=True)
class LongitudinalModes:
    phugoid_omega_rad_s: float
    phugoid_period_s: float
    phugoid_damping_ratio: float
    short_period_omega_rad_s: float | None
    short_period_period_s: float | None


def phugoid_frequency(speed_m_s: float) -> float:
    """Phugoid (long-period) natural frequency omega ~= sqrt(2) g / V
    [rad/s] (Lanchester's approximation)."""
    if speed_m_s <= 0:
        raise ValueError("speed must be positive")
    return math.sqrt(2.0) * G / speed_m_s


def phugoid_damping(lift_to_drag: float) -> float:
    """Phugoid damping ratio zeta ~= 1 / (sqrt(2) (L/D)) [-]."""
    if lift_to_drag <= 0:
        raise ValueError("L/D must be positive")
    return 1.0 / (math.sqrt(2.0) * lift_to_drag)


def short_period_frequency(
    speed_m_s: float,
    density_kg_m3: float,
    wing_area_m2: float,
    mac_m: float,
    pitch_inertia_kg_m2: float,
    cm_alpha_per_rad: float,
) -> float:
    """Short-period natural frequency [rad/s], pitch-stiffness form.

        omega_sp ~= sqrt( -q S c_bar Cm_alpha / I_yy )

    This neglects pitch damping (Cm_q) and the alpha-rate terms, so it
    is a first estimate; it requires Cm_alpha < 0 (stable aircraft).
    """
    if cm_alpha_per_rad >= 0:
        raise ValueError("Cm_alpha must be negative for a stable aircraft")
    if pitch_inertia_kg_m2 <= 0:
        raise ValueError("pitch inertia must be positive")
    q = 0.5 * density_kg_m3 * speed_m_s**2
    return math.sqrt(-q * wing_area_m2 * mac_m * cm_alpha_per_rad / pitch_inertia_kg_m2)


def longitudinal_modes(
    speed_m_s: float,
    lift_to_drag: float,
    density_kg_m3: float | None = None,
    wing_area_m2: float | None = None,
    mac_m: float | None = None,
    pitch_inertia_kg_m2: float | None = None,
    cm_alpha_per_rad: float | None = None,
) -> LongitudinalModes:
    """Phugoid always; short period too when the extra data is given."""
    omega_ph = phugoid_frequency(speed_m_s)
    omega_sp = None
    if None not in (
        density_kg_m3, wing_area_m2, mac_m, pitch_inertia_kg_m2, cm_alpha_per_rad
    ):
        omega_sp = short_period_frequency(
            speed_m_s, density_kg_m3, wing_area_m2, mac_m,  # type: ignore[arg-type]
            pitch_inertia_kg_m2, cm_alpha_per_rad,  # type: ignore[arg-type]
        )
    return LongitudinalModes(
        phugoid_omega_rad_s=omega_ph,
        phugoid_period_s=2.0 * math.pi / omega_ph,
        phugoid_damping_ratio=phugoid_damping(lift_to_drag),
        short_period_omega_rad_s=omega_sp,
        short_period_period_s=(2.0 * math.pi / omega_sp) if omega_sp else None,
    )
