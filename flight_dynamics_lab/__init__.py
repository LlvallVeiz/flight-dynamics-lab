"""flight-dynamics-lab: ISA atmosphere, aircraft performance and
longitudinal stability toolkit (see README.md)."""

from .aircraft import Aircraft, demo_aircraft
from .atmosphere import AtmosphereState, atmosphere, density, pressure, temperature

__all__ = [
    "Aircraft",
    "AtmosphereState",
    "atmosphere",
    "demo_aircraft",
    "density",
    "pressure",
    "temperature",
]

__version__ = "0.1.0"
