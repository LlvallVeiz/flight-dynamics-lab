import math
import unittest

from flight_dynamics_lab.atmosphere import (
    atmosphere,
    density,
    equivalent_airspeed,
    mach_number,
    pressure,
    temperature,
    true_airspeed,
)


class TestISA(unittest.TestCase):
    def test_sea_level_temperature(self):
        self.assertAlmostEqual(temperature(0), 288.15, places=9)

    def test_sea_level_pressure(self):
        self.assertAlmostEqual(pressure(0), 101325.0, places=6)

    def test_sea_level_density(self):
        # p/(R T) = 101325/(287.05*288.15) = 1.2250 kg/m^3
        self.assertAlmostEqual(density(0), 1.225, delta=0.001)

    def test_lapse_rate(self):
        # -6.5 K/km in the troposphere.
        self.assertAlmostEqual(temperature(1000), 281.65, places=9)
        self.assertAlmostEqual(temperature(5000), 255.65, places=9)

    def test_tropopause_temperature(self):
        self.assertAlmostEqual(temperature(11000), 216.65, places=9)

    def test_tropopause_pressure(self):
        # Standard ISA value at 11 km: 22 632 Pa.
        self.assertAlmostEqual(pressure(11000), 22632.0, delta=5.0)

    def test_tropopause_density(self):
        # Standard ISA value at 11 km: 0.3639 kg/m^3.
        self.assertAlmostEqual(density(11000), 0.3639, delta=0.001)

    def test_stratosphere_isothermal(self):
        self.assertAlmostEqual(temperature(15000), 216.65, places=9)
        self.assertAlmostEqual(temperature(20000), 216.65, places=9)

    def test_continuity_at_tropopause(self):
        below = atmosphere(10999.0)
        above = atmosphere(11001.0)
        self.assertAlmostEqual(below.temperature_k, above.temperature_k, delta=0.02)
        self.assertAlmostEqual(below.pressure_pa, above.pressure_pa, delta=15.0)
        self.assertAlmostEqual(
            below.density_kg_m3, above.density_kg_m3, delta=0.001
        )

    def test_pressure_at_20km(self):
        # Standard ISA value at 20 km: ~5 475 Pa.
        self.assertAlmostEqual(pressure(20000), 5475.0, delta=10.0)

    def test_density_decreases_with_altitude(self):
        values = [density(h) for h in (0, 3000, 8000, 11000, 16000, 20000)]
        self.assertEqual(values, sorted(values, reverse=True))

    def test_speed_of_sound_sea_level(self):
        # sqrt(1.4 * 287.05 * 288.15) = 340.3 m/s
        self.assertAlmostEqual(atmosphere(0).speed_of_sound_m_s, 340.3, delta=0.2)

    def test_ideal_gas_consistency(self):
        for h in (0, 5000, 11000, 18000):
            s = atmosphere(h)
            self.assertAlmostEqual(
                s.pressure_pa, s.density_kg_m3 * 287.05 * s.temperature_k, delta=1e-6
            )

    def test_mach_number(self):
        a = atmosphere(0).speed_of_sound_m_s
        self.assertAlmostEqual(mach_number(a, 0), 1.0, places=9)

    def test_eas_tas_round_trip(self):
        tas = true_airspeed(50.0, 8000)
        self.assertGreater(tas, 50.0)  # thinner air: TAS > EAS
        self.assertAlmostEqual(equivalent_airspeed(tas, 8000), 50.0, places=9)

    def test_out_of_range_altitude_rejected(self):
        with self.assertRaises(ValueError):
            atmosphere(-1)
        with self.assertRaises(ValueError):
            atmosphere(20001)


if __name__ == "__main__":
    unittest.main()
