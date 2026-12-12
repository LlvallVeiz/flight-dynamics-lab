"""Flight performance: glide, climb, Breguet range/endurance, turns,
and take-off ground roll.

All formulas are the standard point-mass results (Anderson,
*Introduction to Flight*, ch. 5-6; Phillips, *Mechanics of Flight*).
SI units throughout; speeds are true airspeeds unless stated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .aircraft import Aircraft
from .atmosphere import G, RHO0, density

# --------------------------------------------------------------------------
# Glide
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class GlideResult:
    cl: float
    cd: float
    lift_to_drag: float
    speed_m_s: float
    sink_rate_m_s: float
    glide_angle_deg: float


def _glide_at_cl(aircraft: Aircraft, cl: float, rho: float) -> GlideResult:
    cd = aircraft.drag_coefficient(cl)
    ld = cl / cd
    # Level-flight speed at this CL (lift ~= weight, small glide angle).
    speed = math.sqrt(2.0 * aircraft.weight_n / (rho * aircraft.wing_area_m2 * cl))
    angle = math.atan(1.0 / ld)  # tan(gamma) = D/L
    return GlideResult(
        cl=cl,
        cd=cd,
        lift_to_drag=ld,
        speed_m_s=speed,
        sink_rate_m_s=speed * math.sin(angle),
        glide_angle_deg=math.degrees(angle),
    )


def best_glide_cl(aircraft: Aircraft) -> float:
    """CL for maximum L/D: CL* = sqrt(CD0 / k), where CD0 = k CL*^2."""
    return math.sqrt(aircraft.cd0 / aircraft.induced_factor_k)


def max_lift_to_drag(aircraft: Aircraft) -> float:
    """(L/D)max = 1 / (2 sqrt(CD0 k)) [-]."""
    return 1.0 / (2.0 * math.sqrt(aircraft.cd0 * aircraft.induced_factor_k))


def best_glide(aircraft: Aircraft, density_kg_m3: float = RHO0) -> GlideResult:
    """Best-glide (max range in still air) condition."""
    return _glide_at_cl(aircraft, best_glide_cl(aircraft), density_kg_m3)


def min_sink_cl(aircraft: Aircraft) -> float:
    """CL for minimum sink (minimum power required): sqrt(3 CD0 / k)."""
    return math.sqrt(3.0 * aircraft.cd0 / aircraft.induced_factor_k)


def min_sink(aircraft: Aircraft, density_kg_m3: float = RHO0) -> GlideResult:
    """Minimum-sink (max endurance in a glide) condition."""
    return _glide_at_cl(aircraft, min_sink_cl(aircraft), density_kg_m3)


def glide_range_from_height(aircraft: Aircraft, height_m: float) -> float:
    """Still-air glide range from height: R = h (L/D)max [m]."""
    if height_m < 0:
        raise ValueError("height must be non-negative")
    return height_m * max_lift_to_drag(aircraft)


# --------------------------------------------------------------------------
# Climb and ceiling
# --------------------------------------------------------------------------


def power_required(aircraft: Aircraft, speed_m_s: float, rho: float = RHO0) -> float:
    """Power required for level flight P_r = D V [W]."""
    return aircraft.drag_level_flight(speed_m_s, rho) * speed_m_s


def rate_of_climb(
    aircraft: Aircraft,
    speed_m_s: float,
    altitude_m: float = 0.0,
    thrust_n: float | None = None,
    power_w: float | None = None,
) -> float:
    """Rate of climb from excess power [m/s].

    Jet / thrust form:  ROC = (T - D) V / W.
    Propeller form:     ROC = (eta_p P_shaft - D V) / W.

    With neither argument given, the aircraft's ``max_thrust_n`` is used
    if set, otherwise its ``max_power_w``.  Thrust/power are taken as
    available at the stated altitude (no lapse model is applied here).
    """
    rho = density(altitude_m)
    drag = aircraft.drag_level_flight(speed_m_s, rho)
    if thrust_n is None and power_w is None:
        if aircraft.max_thrust_n is not None:
            thrust_n = aircraft.max_thrust_n
        elif aircraft.max_power_w is not None:
            power_w = aircraft.max_power_w
        else:
            raise ValueError("aircraft has neither max_thrust_n nor max_power_w")
    if thrust_n is not None:
        excess_power = (thrust_n - drag) * speed_m_s
    else:
        assert power_w is not None
        excess_power = aircraft.prop_efficiency * power_w - drag * speed_m_s
    return excess_power / aircraft.weight_n


def max_rate_of_climb(
    aircraft: Aircraft,
    altitude_m: float = 0.0,
    thrust_n: float | None = None,
    power_w: float | None = None,
) -> tuple[float, float]:
    """Best (speed, ROC) at an altitude, by a fine speed scan.

    Returns ``(best_speed_m_s, roc_m_s)``.  The scan runs from
    1.05 Vs to 320 m/s; the parabolic polar is not valid transonically,
    so treat high-speed results as indicative only.
    """
    rho = density(altitude_m)
    v_min = 1.05 * aircraft.stall_speed(rho)
    best_v, best_roc = v_min, -math.inf
    steps = 2000
    for i in range(steps + 1):
        v = v_min + (320.0 - v_min) * i / steps
        roc = rate_of_climb(aircraft, v, altitude_m, thrust_n, power_w)
        if roc > best_roc:
            best_v, best_roc = v, roc
    return best_v, best_roc


def service_ceiling(
    aircraft: Aircraft,
    roc_threshold_m_s: float = 0.5,
    thrust_n: float | None = None,
    power_w: float | None = None,
) -> float:
    """Altitude [m] where best ROC falls to ``roc_threshold_m_s``.

    The conventional service ceiling uses 100 ft/min = 0.508 m/s; the
    default 0.5 m/s is the usual rounded value.  Available thrust/power
    are held constant with altitude unless the caller models lapse by
    passing altitude-specific values elsewhere -- so for a normally
    aspirated piston engine this is an upper bound.  Bisection on
    altitude; returns 0 if the threshold is not met even at sea level,
    and 20000 m if it is still met at the top of the ISA model.
    """
    def roc_at(h: float) -> float:
        return max_rate_of_climb(aircraft, h, thrust_n, power_w)[1]

    if roc_at(0.0) <= roc_threshold_m_s:
        return 0.0
    if roc_at(20000.0) > roc_threshold_m_s:
        return 20000.0
    lo, hi = 0.0, 20000.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if roc_at(mid) > roc_threshold_m_s:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# --------------------------------------------------------------------------
# Breguet range and endurance
# --------------------------------------------------------------------------
#
# Jet:   fuel *weight* flow = c_T * T,  c_T [1/s] (TSFC in weight terms).
#        R = (V / c_T) (L/D) ln(W0/W1),   E = (1 / c_T) (L/D) ln(W0/W1).
# Prop:  fuel *weight* flow = c_P * P_shaft,  c_P [1/m].
#        R = (eta_p / c_P) (L/D) ln(W0/W1),
#        E = (eta_p / (c_P V)) (L/D) ln(W0/W1).
# W0 = weight at start of cruise, W1 = weight at end (same units).


def _check_weights(w0: float, w1: float) -> float:
    if w0 <= 0 or w1 <= 0:
        raise ValueError("weights must be positive")
    if w1 >= w0:
        raise ValueError("end weight W1 must be less than start weight W0")
    return math.log(w0 / w1)


def breguet_range_jet(
    speed_m_s: float, tsfc_per_s: float, lift_to_drag: float, w0: float, w1: float
) -> float:
    """Jet Breguet range R = (V/c_T)(L/D) ln(W0/W1) [m]."""
    if speed_m_s <= 0 or tsfc_per_s <= 0 or lift_to_drag <= 0:
        raise ValueError("speed, tsfc and L/D must be positive")
    return (speed_m_s / tsfc_per_s) * lift_to_drag * _check_weights(w0, w1)


def breguet_endurance_jet(
    tsfc_per_s: float, lift_to_drag: float, w0: float, w1: float
) -> float:
    """Jet Breguet endurance E = (1/c_T)(L/D) ln(W0/W1) [s]."""
    if tsfc_per_s <= 0 or lift_to_drag <= 0:
        raise ValueError("tsfc and L/D must be positive")
    return (1.0 / tsfc_per_s) * lift_to_drag * _check_weights(w0, w1)


def breguet_range_prop(
    prop_efficiency: float, psfc_per_m: float, lift_to_drag: float,
    w0: float, w1: float,
) -> float:
    """Propeller Breguet range R = (eta_p/c_P)(L/D) ln(W0/W1) [m]."""
    if not 0 < prop_efficiency <= 1 or psfc_per_m <= 0 or lift_to_drag <= 0:
        raise ValueError("eta in (0,1], psfc and L/D must be positive")
    return (prop_efficiency / psfc_per_m) * lift_to_drag * _check_weights(w0, w1)


def breguet_endurance_prop(
    speed_m_s: float, prop_efficiency: float, psfc_per_m: float,
    lift_to_drag: float, w0: float, w1: float,
) -> float:
    """Propeller endurance E = (eta_p/(c_P V))(L/D) ln(W0/W1) [s]."""
    if speed_m_s <= 0:
        raise ValueError("speed must be positive")
    return breguet_range_prop(prop_efficiency, psfc_per_m, lift_to_drag, w0, w1) / speed_m_s


# --------------------------------------------------------------------------
# Turn performance (coordinated level turn)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class TurnResult:
    bank_angle_deg: float
    load_factor: float
    speed_m_s: float
    radius_m: float
    rate_rad_s: float
    rate_deg_s: float
    stall_speed_m_s: float


def load_factor(bank_angle_deg: float) -> float:
    """Load factor in a level coordinated turn n = 1 / cos(phi) [-]."""
    if not -90.0 < bank_angle_deg < 90.0:
        raise ValueError("bank angle must be in (-90, 90) degrees")
    return 1.0 / math.cos(math.radians(bank_angle_deg))


def turn_radius(speed_m_s: float, bank_angle_deg: float) -> float:
    """Turn radius R = V^2 / (g sqrt(n^2 - 1)) = V^2 / (g tan phi) [m]."""
    n = load_factor(bank_angle_deg)
    if n <= 1.0:
        raise ValueError("bank angle must be non-zero for a turn")
    return speed_m_s**2 / (G * math.sqrt(n**2 - 1.0))


def turn_rate(speed_m_s: float, bank_angle_deg: float) -> float:
    """Turn rate omega = g sqrt(n^2 - 1) / V [rad/s]."""
    if speed_m_s <= 0:
        raise ValueError("speed must be positive")
    n = load_factor(bank_angle_deg)
    return G * math.sqrt(n**2 - 1.0) / speed_m_s


def turn_performance(
    aircraft: Aircraft,
    speed_m_s: float,
    bank_angle_deg: float,
    density_kg_m3: float = RHO0,
) -> TurnResult:
    """Full coordinated-turn state, incl. stall speed in the turn
    Vs_turn = Vs * sqrt(n)."""
    n = load_factor(bank_angle_deg)
    rate = turn_rate(speed_m_s, bank_angle_deg)
    return TurnResult(
        bank_angle_deg=bank_angle_deg,
        load_factor=n,
        speed_m_s=speed_m_s,
        radius_m=turn_radius(speed_m_s, bank_angle_deg),
        rate_rad_s=rate,
        rate_deg_s=math.degrees(rate),
        stall_speed_m_s=aircraft.stall_speed(density_kg_m3, load_factor=n),
    )


# --------------------------------------------------------------------------
# Take-off ground roll (numerical integration)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class TakeoffResult:
    ground_roll_m: float
    liftoff_speed_m_s: float
    time_s: float


def takeoff_ground_roll(
    aircraft: Aircraft,
    thrust_n: float | None = None,
    altitude_m: float = 0.0,
    mu: float = 0.02,
    cl_ground: float = 0.2,
    liftoff_factor: float = 1.1,
    dt: float = 0.01,
) -> TakeoffResult:
    """Ground-roll distance by integrating the equation of motion.

        m dv/dt = T - D - mu (W - L),     dx/dt = v

    with constant thrust, rolling-friction coefficient ``mu``
    (~0.02 dry concrete, ~0.05-0.10 grass; Anderson ch. 6), a fixed
    ground-roll lift coefficient ``cl_ground`` and lift-off at
    ``liftoff_factor`` times the stall speed (1.1 Vs is the usual
    textbook value).  Integrated with RK4.  For a propeller aircraft,
    pass an equivalent mean thrust over the roll.
    """
    if thrust_n is None:
        if aircraft.max_thrust_n is None:
            raise ValueError("pass thrust_n (or set aircraft.max_thrust_n)")
        thrust_n = aircraft.max_thrust_n
    if mu < 0:
        raise ValueError("mu must be non-negative")
    rho = density(altitude_m)
    v_lo = liftoff_factor * aircraft.stall_speed(rho)
    weight = aircraft.weight_n

    def accel(v: float) -> float:
        q = aircraft.dynamic_pressure(v, rho)
        lift = q * aircraft.wing_area_m2 * cl_ground
        drag = q * aircraft.wing_area_m2 * aircraft.drag_coefficient(cl_ground)
        friction = mu * max(weight - lift, 0.0)
        return (thrust_n - drag - friction) / aircraft.mass_kg

    if accel(0.0) <= 0:
        raise ValueError("thrust insufficient to overcome rolling friction")

    x = v = t = 0.0
    while v < v_lo:
        # Classic RK4 on (x, v).
        def deriv(vv: float) -> tuple[float, float]:
            return vv, accel(vv)

        k1x, k1v = deriv(v)
        k2x, k2v = deriv(v + 0.5 * dt * k1v)
        k3x, k3v = deriv(v + 0.5 * dt * k2v)
        k4x, k4v = deriv(v + dt * k3v)
        x += dt * (k1x + 2 * k2x + 2 * k3x + k4x) / 6.0
        v += dt * (k1v + 2 * k2v + 2 * k3v + k4v) / 6.0
        t += dt
        if t > 600.0:
            raise ValueError("take-off roll did not reach lift-off speed")
    return TakeoffResult(ground_roll_m=x, liftoff_speed_m_s=v_lo, time_s=t)
