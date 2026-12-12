"""Command-line interface: atmosphere / performance / turn / stability / plot.

Examples::

    python -m flight_dynamics_lab atmosphere --altitude 5000
    python -m flight_dynamics_lab performance
    python -m flight_dynamics_lab turn --speed 60 --bank 45
    python -m flight_dynamics_lab stability --cg 0.25
    python -m flight_dynamics_lab plot --output-dir plots
"""

from __future__ import annotations

import argparse
import math
import os
import sys

from . import performance as perf
from . import stability as stab
from .aircraft import demo_aircraft
from .atmosphere import RHO0, atmosphere, density


def _cmd_atmosphere(args: argparse.Namespace) -> int:
    state = atmosphere(args.altitude)
    print(f"ISA atmosphere at {state.altitude_m:.0f} m")
    print(f"  temperature      : {state.temperature_k:9.2f} K "
          f"({state.temperature_k - 273.15:.2f} degC)")
    print(f"  pressure         : {state.pressure_pa:9.1f} Pa")
    print(f"  density          : {state.density_kg_m3:9.4f} kg/m^3")
    print(f"  speed of sound   : {state.speed_of_sound_m_s:9.2f} m/s")
    print(f"  sigma / delta / theta : {state.density_ratio:.4f} / "
          f"{state.pressure_ratio:.4f} / {state.temperature_ratio:.4f}")
    return 0


def _cmd_performance(args: argparse.Namespace) -> int:
    ac = demo_aircraft()
    rho = density(args.altitude)
    vs = ac.stall_speed(rho)
    glide = perf.best_glide(ac, rho)
    sink = perf.min_sink(ac, rho)
    v_climb, roc = perf.max_rate_of_climb(ac, args.altitude)
    # Mean thrust over the roll for the demo prop aircraft, from
    # T = eta P / V evaluated near lift-off (textbook approximation).
    v_lo = 1.1 * vs
    thrust = ac.prop_efficiency * (ac.max_power_w or 0.0) / max(v_lo, 1.0)
    takeoff = perf.takeoff_ground_roll(ac, thrust_n=thrust, altitude_m=args.altitude)
    print(f"{ac.name}: m={ac.mass_kg:.0f} kg, S={ac.wing_area_m2} m^2, "
          f"AR={ac.ar:.2f}, CD0={ac.cd0}, e={ac.oswald_e}, CLmax={ac.cl_max}")
    print(f"Altitude {args.altitude:.0f} m, rho={rho:.4f} kg/m^3")
    print(f"  stall speed        : {vs:7.2f} m/s ({vs * 1.94384:.1f} kt)")
    print(f"  best glide         : CL*={glide.cl:.3f}, (L/D)max={glide.lift_to_drag:.2f}, "
          f"V={glide.speed_m_s:.2f} m/s, sink={glide.sink_rate_m_s:.2f} m/s")
    print(f"  min sink           : CL={sink.cl:.3f}, V={sink.speed_m_s:.2f} m/s, "
          f"sink={sink.sink_rate_m_s:.2f} m/s")
    print(f"  max rate of climb  : {roc:7.2f} m/s at {v_climb:.1f} m/s "
          f"(constant sea-level power; upper bound at altitude)")
    print(f"  take-off ground roll: {takeoff.ground_roll_m:7.1f} m "
          f"(lift-off {takeoff.liftoff_speed_m_s:.1f} m/s, {takeoff.time_s:.1f} s)")
    return 0


def _cmd_turn(args: argparse.Namespace) -> int:
    ac = demo_aircraft()
    rho = density(args.altitude)
    result = perf.turn_performance(ac, args.speed, args.bank, rho)
    print(f"Coordinated level turn at {args.speed:.1f} m/s, bank {args.bank:.1f} deg, "
          f"altitude {args.altitude:.0f} m")
    print(f"  load factor        : {result.load_factor:.3f} g")
    print(f"  turn radius        : {result.radius_m:.1f} m")
    print(f"  turn rate          : {result.rate_deg_s:.2f} deg/s")
    print(f"  stall speed in turn: {result.stall_speed_m_s:.2f} m/s "
          f"(level {ac.stall_speed(rho):.2f} m/s)")
    return 0


def _cmd_stability(args: argparse.Namespace) -> int:
    ac = demo_aircraft()
    a_w = stab.lift_curve_slope(ac.ar)
    a_t = stab.lift_curve_slope(args.tail_ar)
    v_h = stab.tail_volume_coefficient(
        args.tail_area, args.tail_arm, ac.wing_area_m2, args.mac
    )
    h_n = stab.neutral_point(args.wing_ac, v_h, a_w, a_t, args.downwash)
    sm = stab.static_margin(h_n, args.cg)
    modes = stab.longitudinal_modes(
        speed_m_s=args.speed,
        lift_to_drag=perf.max_lift_to_drag(ac),
        density_kg_m3=density(args.altitude),
        wing_area_m2=ac.wing_area_m2,
        mac_m=args.mac,
        pitch_inertia_kg_m2=args.pitch_inertia,
        cm_alpha_per_rad=stab.cm_alpha(a_w, sm),
    )
    print(f"Longitudinal static stability ({ac.name})")
    print(f"  lift slopes a_w / a_t : {a_w:.3f} / {a_t:.3f} per rad")
    print(f"  tail volume V_H       : {v_h:.3f}")
    print(f"  neutral point h_n     : {h_n:.3f} MAC")
    print(f"  CG h_cg               : {args.cg:.3f} MAC")
    print(f"  static margin         : {sm:+.3f} MAC "
          f"({'STABLE' if sm > 0 else 'UNSTABLE'})")
    print(f"  phugoid               : omega={modes.phugoid_omega_rad_s:.3f} rad/s, "
          f"T={modes.phugoid_period_s:.1f} s, zeta={modes.phugoid_damping_ratio:.3f}")
    if modes.short_period_omega_rad_s is not None:
        print(f"  short period (approx) : omega={modes.short_period_omega_rad_s:.3f} rad/s, "
              f"T={modes.short_period_period_s:.2f} s")
    return 0


def _cmd_plot(args: argparse.Namespace) -> int:
    import matplotlib

    matplotlib.use("Agg")  # headless: write files, never open a window
    import matplotlib.pyplot as plt
    import numpy as np

    os.makedirs(args.output_dir, exist_ok=True)
    ac = demo_aircraft()
    written: list[str] = []

    # 1. ISA atmosphere profiles.
    h = np.linspace(0, 20000, 401)
    states = [atmosphere(float(x)) for x in h]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    axes[0].plot([s.temperature_k for s in states], h / 1000)
    axes[0].set_xlabel("Temperature [K]")
    axes[1].plot([s.pressure_pa / 1000 for s in states], h / 1000)
    axes[1].set_xlabel("Pressure [kPa]")
    axes[2].plot([s.density_kg_m3 for s in states], h / 1000)
    axes[2].set_xlabel("Density [kg/m^3]")
    axes[0].set_ylabel("Altitude [km]")
    for ax in axes:
        ax.axhline(11, color="grey", linestyle="--", linewidth=0.8)
        ax.grid(True, alpha=0.3)
    fig.suptitle("ISA standard atmosphere (dashed: tropopause, 11 km)")
    fig.tight_layout()
    path = os.path.join(args.output_dir, "isa_atmosphere.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    written.append(path)

    # 2. Drag polar + L/D.
    cl = np.linspace(0.01, 1.6, 300)
    cd = ac.cd0 + ac.induced_factor_k * cl**2
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(cd, cl)
    axes[0].set_xlabel("CD [-]")
    axes[0].set_ylabel("CL [-]")
    axes[0].set_title("Parabolic drag polar")
    axes[1].plot(cl, cl / cd)
    axes[1].axvline(perf.best_glide_cl(ac), color="grey", linestyle="--", linewidth=0.8)
    axes[1].set_xlabel("CL [-]")
    axes[1].set_ylabel("L/D [-]")
    axes[1].set_title("Lift-to-drag ratio")
    for ax in axes:
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = os.path.join(args.output_dir, "drag_polar.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    written.append(path)

    # 3. Power required / available and ROC vs altitude.
    rho = RHO0
    v = np.linspace(1.05 * ac.stall_speed(rho), 90, 300)
    p_req = np.array([perf.power_required(ac, float(x), rho) for x in v]) / 1000
    p_av = ac.prop_efficiency * (ac.max_power_w or 0.0) / 1000
    alts = np.linspace(0, 6000, 25)
    rocs = [perf.max_rate_of_climb(ac, float(a))[1] for a in alts]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(v, p_req, label="Power required")
    axes[0].axhline(p_av, color="tab:orange", label="Power available")
    axes[0].set_xlabel("True airspeed [m/s]")
    axes[0].set_ylabel("Power [kW]")
    axes[0].legend()
    axes[1].plot(rocs, alts / 1000)
    axes[1].axvline(0.5, color="grey", linestyle="--", linewidth=0.8)
    axes[1].set_xlabel("Max rate of climb [m/s]")
    axes[1].set_ylabel("Altitude [km]")
    axes[1].set_title("ROC vs altitude (constant power)")
    for ax in axes:
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = os.path.join(args.output_dir, "power_and_climb.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    written.append(path)

    for path in written:
        print(f"wrote {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="flight-dynamics-lab",
        description="Atmospheric flight-dynamics and performance toolkit.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("atmosphere", help="ISA state at an altitude")
    p.add_argument("--altitude", type=float, default=0.0, help="altitude [m]")
    p.set_defaults(func=_cmd_atmosphere)

    p = sub.add_parser("performance", help="demo-aircraft performance summary")
    p.add_argument("--altitude", type=float, default=0.0, help="altitude [m]")
    p.set_defaults(func=_cmd_performance)

    p = sub.add_parser("turn", help="coordinated level turn")
    p.add_argument("--speed", type=float, default=60.0, help="true airspeed [m/s]")
    p.add_argument("--bank", type=float, default=45.0, help="bank angle [deg]")
    p.add_argument("--altitude", type=float, default=0.0, help="altitude [m]")
    p.set_defaults(func=_cmd_turn)

    p = sub.add_parser("stability", help="longitudinal static stability")
    p.add_argument("--cg", type=float, default=0.25, help="CG position [fraction MAC]")
    p.add_argument("--wing-ac", type=float, default=0.25, help="wing-body AC [fraction MAC]")
    p.add_argument("--tail-area", type=float, default=2.6, help="tail area [m^2]")
    p.add_argument("--tail-arm", type=float, default=4.3, help="tail arm [m]")
    p.add_argument("--tail-ar", type=float, default=4.0, help="tail aspect ratio")
    p.add_argument("--mac", type=float, default=1.5, help="mean aerodynamic chord [m]")
    p.add_argument("--downwash", type=float, default=0.35, help="d_eps/d_alpha [-]")
    p.add_argument("--speed", type=float, default=55.0, help="true airspeed [m/s]")
    p.add_argument("--altitude", type=float, default=0.0, help="altitude [m]")
    p.add_argument("--pitch-inertia", type=float, default=1800.0,
                   help="I_yy [kg m^2] (representative light-aircraft value)")
    p.set_defaults(func=_cmd_stability)

    p = sub.add_parser("plot", help="write matplotlib plots to a directory")
    p.add_argument("--output-dir", default="plots", help="output directory")
    p.set_defaults(func=_cmd_plot)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
