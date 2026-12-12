import contextlib
import io
import math
import os
import tempfile
import unittest

from flight_dynamics_lab import stability as stab
from flight_dynamics_lab.cli import main


class TestStability(unittest.TestCase):
    def test_lift_curve_slope_limits(self):
        # AR -> infinity recovers the section slope 2 pi.
        self.assertAlmostEqual(stab.lift_curve_slope(1e6), 2 * math.pi, delta=1e-4)
        # AR = 6: 2 pi * 6 / 8 = 4.712 per rad.
        self.assertAlmostEqual(stab.lift_curve_slope(6.0), 4.7124, delta=1e-3)

    def test_tail_volume_coefficient(self):
        # V_H = S_t l_t / (S c) = 2.6*4.3/(16.2*1.5)
        vh = stab.tail_volume_coefficient(2.6, 4.3, 16.2, 1.5)
        self.assertAlmostEqual(vh, 2.6 * 4.3 / (16.2 * 1.5), places=12)
        self.assertTrue(0.4 < vh < 0.7)  # typical light-aircraft range

    def test_neutral_point_aft_of_wing_ac(self):
        h_n = stab.neutral_point(0.25, 0.46, 4.9, 3.9, 0.35)
        self.assertGreater(h_n, 0.25)

    def test_bigger_tail_moves_neutral_point_aft(self):
        small = stab.neutral_point(0.25, 0.3, 4.9, 3.9, 0.35)
        big = stab.neutral_point(0.25, 0.6, 4.9, 3.9, 0.35)
        self.assertGreater(big, small)

    def test_static_margin_sign(self):
        h_n = stab.neutral_point(0.25, 0.46, 4.9, 3.9, 0.35)
        self.assertGreater(stab.static_margin(h_n, 0.25), 0.0)   # CG ahead: stable
        self.assertLess(stab.static_margin(h_n, 0.60), 0.0)      # CG behind: unstable
        self.assertTrue(stab.is_statically_stable(h_n, 0.25))
        self.assertFalse(stab.is_statically_stable(h_n, 0.60))

    def test_cm_alpha_negative_when_stable(self):
        self.assertLess(stab.cm_alpha(4.9, 0.10), 0.0)
        self.assertGreater(stab.cm_alpha(4.9, -0.05), 0.0)

    def test_phugoid_frequency(self):
        # omega = sqrt(2) g / V; at V = 50 m/s -> 0.277 rad/s, T ~ 22.6 s
        omega = stab.phugoid_frequency(50.0)
        self.assertAlmostEqual(omega, math.sqrt(2) * 9.80665 / 50.0, places=12)
        self.assertAlmostEqual(2 * math.pi / omega, 22.65, delta=0.05)

    def test_phugoid_slower_at_higher_speed(self):
        self.assertLess(stab.phugoid_frequency(100.0), stab.phugoid_frequency(50.0))

    def test_short_period_frequency(self):
        omega = stab.short_period_frequency(
            speed_m_s=55.0, density_kg_m3=1.225, wing_area_m2=16.2,
            mac_m=1.5, pitch_inertia_kg_m2=1800.0, cm_alpha_per_rad=-0.5,
        )
        q = 0.5 * 1.225 * 55.0**2
        self.assertAlmostEqual(
            omega, math.sqrt(q * 16.2 * 1.5 * 0.5 / 1800.0), places=9
        )
        # Short period is much faster than the phugoid.
        self.assertGreater(omega, 5 * stab.phugoid_frequency(55.0))

    def test_short_period_rejects_unstable_cm_alpha(self):
        with self.assertRaises(ValueError):
            stab.short_period_frequency(55.0, 1.225, 16.2, 1.5, 1800.0, 0.1)

    def test_longitudinal_modes_bundle(self):
        modes = stab.longitudinal_modes(55.0, lift_to_drag=10.0)
        self.assertGreater(modes.phugoid_period_s, 10.0)
        self.assertIsNone(modes.short_period_omega_rad_s)
        self.assertAlmostEqual(
            modes.phugoid_damping_ratio, 1.0 / (math.sqrt(2) * 10.0), places=12
        )


def run_cli(argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = main(argv)
    return code, out.getvalue()


class TestCLI(unittest.TestCase):
    def test_atmosphere_command(self):
        code, out = run_cli(["atmosphere", "--altitude", "11000"])
        self.assertEqual(code, 0)
        self.assertIn("216.65", out)

    def test_performance_command(self):
        code, out = run_cli(["performance"])
        self.assertEqual(code, 0)
        self.assertIn("stall speed", out)
        self.assertIn("best glide", out)

    def test_turn_command(self):
        code, out = run_cli(["turn", "--speed", "50", "--bank", "45"])
        self.assertEqual(code, 0)
        self.assertIn("254.9", out)  # radius V^2/g at 45 deg bank

    def test_stability_command(self):
        code, out = run_cli(["stability", "--cg", "0.25"])
        self.assertEqual(code, 0)
        self.assertIn("static margin", out)
        self.assertIn("STABLE", out)

    def test_plot_command_writes_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, out = run_cli(["plot", "--output-dir", tmp])
            self.assertEqual(code, 0)
            for name in ("isa_atmosphere.png", "drag_polar.png",
                         "power_and_climb.png"):
                self.assertTrue(os.path.getsize(os.path.join(tmp, name)) > 0)

    def test_bad_altitude_returns_error_code(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = main(["atmosphere", "--altitude", "30000"])
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
