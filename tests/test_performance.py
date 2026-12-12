import math
import unittest

from flight_dynamics_lab import performance as perf
from flight_dynamics_lab.aircraft import Aircraft, demo_aircraft
from flight_dynamics_lab.atmosphere import density

G = 9.80665


def make_aircraft(**overrides):
    params = dict(
        mass_kg=1000.0, wing_area_m2=16.0, span_m=11.0,
        cd0=0.03, oswald_e=0.8, cl_max=1.6,
    )
    params.update(overrides)
    return Aircraft(**params)


class TestAircraftModel(unittest.TestCase):
    def test_aspect_ratio_from_span(self):
        ac = make_aircraft()
        self.assertAlmostEqual(ac.ar, 121.0 / 16.0, places=9)

    def test_induced_factor(self):
        ac = make_aircraft()
        self.assertAlmostEqual(
            ac.induced_factor_k, 1.0 / (math.pi * ac.ar * 0.8), places=12
        )

    def test_drag_polar(self):
        ac = make_aircraft()
        self.assertAlmostEqual(ac.drag_coefficient(0.0), 0.03, places=12)
        self.assertAlmostEqual(
            ac.drag_coefficient(0.5), 0.03 + ac.induced_factor_k * 0.25, places=12
        )

    def test_stall_speed_known_case(self):
        ac = make_aircraft()
        expected = math.sqrt(2 * 1000 * G / (1.225 * 16.0 * 1.6))
        self.assertAlmostEqual(ac.stall_speed(1.225), expected, places=9)
        self.assertAlmostEqual(expected, 25.0, delta=0.05)

    def test_demo_aircraft_stall_speed_plausible(self):
        # C172-class: published stall ~48 kt = 24.7 m/s; model ~25 m/s.
        vs = demo_aircraft().stall_speed()
        self.assertTrue(23.0 < vs < 27.0)

    def test_stall_speed_rises_with_altitude(self):
        ac = make_aircraft()
        self.assertGreater(ac.stall_speed(density(5000)), ac.stall_speed(density(0)))

    def test_level_flight_lift_balances_weight(self):
        ac = make_aircraft()
        v, rho = 55.0, 1.225
        cl = ac.cl_for_level_flight(v, rho)
        self.assertAlmostEqual(ac.lift(cl, v, rho), ac.weight_n, delta=1e-6)

    def test_invalid_aircraft_rejected(self):
        with self.assertRaises(ValueError):
            make_aircraft(span_m=None)  # no span, no AR
        with self.assertRaises(ValueError):
            make_aircraft(oswald_e=1.5)


class TestGlide(unittest.TestCase):
    def test_best_glide_cl(self):
        ac = make_aircraft()
        self.assertAlmostEqual(
            perf.best_glide_cl(ac), math.sqrt(0.03 / ac.induced_factor_k), places=12
        )

    def test_at_best_glide_parasite_equals_induced(self):
        ac = make_aircraft()
        cl = perf.best_glide_cl(ac)
        self.assertAlmostEqual(ac.cd0, ac.induced_factor_k * cl**2, places=12)
        self.assertAlmostEqual(ac.drag_coefficient(cl), 2 * ac.cd0, places=12)

    def test_max_lift_to_drag(self):
        ac = make_aircraft()
        expected = 1.0 / (2 * math.sqrt(0.03 * ac.induced_factor_k))
        self.assertAlmostEqual(perf.max_lift_to_drag(ac), expected, places=12)
        # L/D at CL* equals (L/D)max, and beats neighbouring CLs.
        cl = perf.best_glide_cl(ac)
        self.assertAlmostEqual(ac.lift_to_drag(cl), expected, places=9)
        self.assertGreater(ac.lift_to_drag(cl), ac.lift_to_drag(cl * 1.3))
        self.assertGreater(ac.lift_to_drag(cl), ac.lift_to_drag(cl * 0.7))

    def test_min_sink_slower_and_shallower_sink_than_best_glide(self):
        ac = make_aircraft()
        bg, ms = perf.best_glide(ac), perf.min_sink(ac)
        self.assertLess(ms.speed_m_s, bg.speed_m_s)
        self.assertLess(ms.sink_rate_m_s, bg.sink_rate_m_s)
        self.assertAlmostEqual(
            perf.min_sink_cl(ac), math.sqrt(3) * perf.best_glide_cl(ac), places=12
        )

    def test_glide_range_from_height(self):
        ac = make_aircraft()
        self.assertAlmostEqual(
            perf.glide_range_from_height(ac, 1000.0),
            1000.0 * perf.max_lift_to_drag(ac),
            places=9,
        )


class TestClimb(unittest.TestCase):
    def test_rate_of_climb_jet_form(self):
        ac = make_aircraft(max_thrust_n=4000.0)
        v = 60.0
        expected = (4000.0 - ac.drag_level_flight(v)) * v / ac.weight_n
        # density(0) from p/(R T) differs from rounded rho0=1.225 by ~1e-5
        self.assertAlmostEqual(perf.rate_of_climb(ac, v), expected, delta=1e-3)

    def test_rate_of_climb_prop_form(self):
        ac = demo_aircraft()
        v = 40.0
        expected = (
            ac.prop_efficiency * ac.max_power_w - ac.drag_level_flight(v) * v
        ) / ac.weight_n
        # density(0) from p/(R T) differs from rounded rho0=1.225 by ~1e-5
        self.assertAlmostEqual(perf.rate_of_climb(ac, v), expected, delta=1e-3)

    def test_demo_aircraft_climbs(self):
        _, roc = perf.max_rate_of_climb(demo_aircraft(), 0.0)
        self.assertTrue(2.0 < roc < 8.0)  # C172-class ~3-4 m/s

    def test_roc_falls_with_altitude_at_constant_power(self):
        ac = demo_aircraft()
        _, roc0 = perf.max_rate_of_climb(ac, 0.0)
        _, roc3 = perf.max_rate_of_climb(ac, 3000.0)
        self.assertLess(roc3, roc0)

    def test_service_ceiling_positive_and_consistent(self):
        ac = demo_aircraft()
        ceiling = perf.service_ceiling(ac)
        self.assertGreater(ceiling, 0.0)
        if ceiling < 20000.0:
            _, roc = perf.max_rate_of_climb(ac, ceiling)
            self.assertAlmostEqual(roc, 0.5, delta=0.05)


class TestBreguet(unittest.TestCase):
    def test_jet_range_known_case(self):
        # (200 / 2e-4) * 15 * ln(2) = 1.0397e7 m
        r = perf.breguet_range_jet(200.0, 2e-4, 15.0, 20000.0, 10000.0)
        self.assertAlmostEqual(r, 1e6 * 15 * math.log(2), delta=1.0)

    def test_jet_endurance_is_range_over_speed(self):
        e = perf.breguet_endurance_jet(2e-4, 15.0, 20000.0, 10000.0)
        r = perf.breguet_range_jet(200.0, 2e-4, 15.0, 20000.0, 10000.0)
        self.assertAlmostEqual(e, r / 200.0, delta=1e-6)

    def test_prop_range_known_case(self):
        # (0.8 / 1e-6) * 10 * ln(1.25)
        r = perf.breguet_range_prop(0.8, 1e-6, 10.0, 1250.0, 1000.0)
        self.assertAlmostEqual(r, 0.8e6 * 10 * math.log(1.25), delta=1.0)

    def test_prop_endurance_is_range_over_speed(self):
        e = perf.breguet_endurance_prop(50.0, 0.8, 1e-6, 10.0, 1250.0, 1000.0)
        r = perf.breguet_range_prop(0.8, 1e-6, 10.0, 1250.0, 1000.0)
        self.assertAlmostEqual(e, r / 50.0, delta=1e-6)

    def test_more_fuel_more_range(self):
        r1 = perf.breguet_range_jet(200.0, 2e-4, 15.0, 20000.0, 18000.0)
        r2 = perf.breguet_range_jet(200.0, 2e-4, 15.0, 20000.0, 14000.0)
        self.assertGreater(r2, r1)

    def test_invalid_weights_rejected(self):
        with self.assertRaises(ValueError):
            perf.breguet_range_jet(200.0, 2e-4, 15.0, 10000.0, 10000.0)


class TestTurn(unittest.TestCase):
    def test_load_factor_60_degrees_is_2g(self):
        self.assertAlmostEqual(perf.load_factor(60.0), 2.0, places=9)

    def test_load_factor_level_is_1g(self):
        self.assertAlmostEqual(perf.load_factor(0.0), 1.0, places=12)

    def test_turn_radius_known_case(self):
        # V=50 m/s, bank 45 deg: R = V^2/(g tan45) = 2500/9.80665
        self.assertAlmostEqual(
            perf.turn_radius(50.0, 45.0), 2500.0 / G, delta=1e-6
        )

    def test_turn_rate_known_case(self):
        # omega = g tan(phi)/V = 9.80665/50 rad/s at 45 deg
        self.assertAlmostEqual(perf.turn_rate(50.0, 45.0), G / 50.0, places=12)

    def test_radius_times_rate_equals_speed(self):
        r = perf.turn_radius(70.0, 30.0)
        omega = perf.turn_rate(70.0, 30.0)
        self.assertAlmostEqual(r * omega, 70.0, delta=1e-9)

    def test_stall_speed_in_turn_scales_with_sqrt_n(self):
        ac = make_aircraft()
        result = perf.turn_performance(ac, 60.0, 60.0)  # n = 2
        self.assertAlmostEqual(
            result.stall_speed_m_s, ac.stall_speed() * math.sqrt(2.0), places=9
        )

    def test_steeper_bank_tighter_turn(self):
        self.assertLess(perf.turn_radius(60.0, 60.0), perf.turn_radius(60.0, 30.0))
        self.assertGreater(perf.turn_rate(60.0, 60.0), perf.turn_rate(60.0, 30.0))


class TestTakeoff(unittest.TestCase):
    def test_ground_roll_positive(self):
        ac = make_aircraft()
        result = perf.takeoff_ground_roll(ac, thrust_n=4000.0)
        self.assertGreater(result.ground_roll_m, 0.0)
        self.assertAlmostEqual(
            result.liftoff_speed_m_s, 1.1 * ac.stall_speed(), delta=1e-3
        )
        self.assertGreater(result.time_s, 0.0)

    def test_ground_roll_grows_with_mass(self):
        light = perf.takeoff_ground_roll(make_aircraft(mass_kg=800.0), thrust_n=4000.0)
        heavy = perf.takeoff_ground_roll(make_aircraft(mass_kg=1200.0), thrust_n=4000.0)
        self.assertGreater(heavy.ground_roll_m, light.ground_roll_m)

    def test_ground_roll_shrinks_with_thrust(self):
        ac = make_aircraft()
        weak = perf.takeoff_ground_roll(ac, thrust_n=3000.0)
        strong = perf.takeoff_ground_roll(ac, thrust_n=6000.0)
        self.assertLess(strong.ground_roll_m, weak.ground_roll_m)

    def test_ground_roll_grows_with_friction(self):
        ac = make_aircraft()
        paved = perf.takeoff_ground_roll(ac, thrust_n=4000.0, mu=0.02)
        grass = perf.takeoff_ground_roll(ac, thrust_n=4000.0, mu=0.08)
        self.assertGreater(grass.ground_roll_m, paved.ground_roll_m)

    def test_insufficient_thrust_rejected(self):
        ac = make_aircraft()
        with self.assertRaises(ValueError):
            perf.takeoff_ground_roll(ac, thrust_n=10.0)


if __name__ == "__main__":
    unittest.main()
