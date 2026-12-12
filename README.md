# flight-dynamics-lab

Atmospheric flight-dynamics and aircraft-performance toolkit, built from
scratch in Python (standard library + NumPy/Matplotlib for plotting only;
all physics is plain `math`).

It covers, with textbook point-mass models:

- **ISA standard atmosphere** (0–20 km): troposphere with the −6.5 K/km
  lapse rate plus the isothermal lower stratosphere at 216.65 K.
- **Aircraft model** with a parabolic drag polar `CD = CD0 + k·CL²`.
- **Glide**: best-glide and minimum-sink conditions.
- **Climb**: rate of climb from excess power (jet and propeller forms),
  best-climb speed search, service ceiling.
- **Breguet** range/endurance (jet and propeller forms).
- **Turn performance**: load factor, radius, rate, stall speed in a turn.
- **Longitudinal static stability**: neutral point from tail volume,
  static margin, phugoid and short-period approximations.
- **Take-off ground roll** by RK4 integration of the equation of motion.
- **CLI + plots** (Matplotlib, Agg backend, files written to disk).

## Quick start

Requires Python ≥ 3.10. NumPy and Matplotlib are only needed for the
`plot` command.

```bash
python3 -m flight_dynamics_lab atmosphere --altitude 11000
python3 -m flight_dynamics_lab performance
python3 -m flight_dynamics_lab turn --speed 60 --bank 45
python3 -m flight_dynamics_lab stability --cg 0.25
python3 -m flight_dynamics_lab plot --output-dir plots
python3 -m unittest discover -s tests -v
```

Example output (`performance`, sea level, C172-class demo aircraft):

```
C172-class demo: m=1043 kg, S=16.2 m^2, AR=7.47, CD0=0.037, e=0.8, CLmax=1.6
Altitude 0 m, rho=1.2250 kg/m^3
  stall speed        :   25.38 m/s (49.3 kt)
  best glide         : CL*=0.833, (L/D)max=11.26, V=35.17 m/s, sink=3.11 m/s
  min sink           : CL=1.443, V=26.72 m/s, sink=2.73 m/s
  max rate of climb  :    6.57 m/s at 26.7 m/s (constant sea-level power; upper bound at altitude)
  take-off ground roll:   132.6 m (lift-off 27.9 m/s, 9.4 s)
```

## Physics and formulas

### ISA atmosphere (`atmosphere.py`)

Defining constants (ICAO Doc 7488 / ISO 2533): sea-level temperature
`T0 = 288.15 K`, pressure `p0 = 101325 Pa`, density `ρ0 = 1.225 kg/m³`,
specific gas constant `R = 287.05 J/(kg·K)`, `g = 9.80665 m/s²`.

| Layer | Altitude | Temperature |
|---|---|---|
| Troposphere | 0–11 km | `T = T0 + L·h`, `L = −6.5 K/km` |
| Lower stratosphere | 11–20 km | `T = 216.65 K` (isothermal) |

Pressure comes from hydrostatic equilibrium `dp = −ρ g dh` with the
ideal-gas law `p = ρ R T`:

- gradient layer: `p = p0 (T/T0)^(−g/(R L))`
- isothermal layer: `p = p₁₁ exp(−g (h−11000)/(R T₁₁))`
- density in both layers: `ρ = p/(R T)` (continuous at the tropopause:
  at 11 km, `T = 216.65 K`, `p ≈ 22 632 Pa`, `ρ ≈ 0.364 kg/m³`)

Also: speed of sound `a = √(γ R T)` (γ = 1.4), Mach number, and
equivalent/true airspeed conversion `V_e = V √(ρ/ρ0)` (incompressible).

### Aircraft and drag polar (`aircraft.py`)

Parabolic polar `CD = CD0 + k CL²` with induced-drag factor
`k = 1/(π AR e)`, `AR = b²/S`. Stall speed
`Vs = √(2 n W / (ρ S CLmax))`; level-flight lift coefficient
`CL = 2 n W / (ρ V² S)`.

The built-in demo aircraft is a Cessna-172-class light aeroplane:
mass 1043 kg, wing area 16.2 m², span 11.0 m, shaft power 119 kW
(160 hp) are published class figures; `CD0 = 0.037`, Oswald `e = 0.80`,
`CLmax = 1.6` are representative textbook values (Anderson,
*Introduction to Flight*), not certified flight-manual data. Its
sea-level stall speed (25.4 m/s ≈ 49 kt) and `(L/D)max ≈ 11.3` are in
line with the type.

### Glide (`performance.py`)

- Best glide (max L/D): `CL* = √(CD0/k)`, where parasite drag equals
  induced drag; `(L/D)max = 1/(2√(CD0 k))`.
- Minimum sink (min power required): `CL = √(3 CD0/k)`, slower than
  best glide, at `(L/D) = (√3/2)(L/D)max`.
- Still-air glide range from height `h`: `R = h (L/D)max`.

### Climb and ceiling

Rate of climb is excess power over weight:

- jet: `ROC = (T − D) V / W`
- propeller: `ROC = (η_p P_shaft − D V) / W`

Best-climb speed is found by scanning speed; the **service ceiling** is
the altitude where best ROC falls to 0.5 m/s (≈100 ft/min), found by
bisection. Available thrust/power and propeller efficiency are held
constant with speed and altitude (no engine-lapse or η(V) model), so
climb and ceiling figures are upper bounds — for the demo aircraft the
constant-η model overstates ROC at low speed, where a real fixed-pitch
propeller is much less efficient.

### Breguet range and endurance

With `W0`/`W1` the weights at the start/end of cruise:

- jet, TSFC `c_T` [1/s] (fuel *weight* flow per unit thrust):
  `R = (V/c_T)(L/D) ln(W0/W1)`, `E = (1/c_T)(L/D) ln(W0/W1)`
- propeller, PSFC `c_P` [1/m] (fuel *weight* flow per unit shaft power):
  `R = (η_p/c_P)(L/D) ln(W0/W1)`, `E = (η_p/(c_P V))(L/D) ln(W0/W1)`

### Turns

Coordinated level turn at bank angle φ: load factor `n = 1/cos φ`,
radius `R = V²/(g√(n²−1)) = V²/(g tan φ)`, rate `ω = g√(n²−1)/V`,
stall speed in the turn `Vs·√n` (60° bank ⇒ 2 g ⇒ stall speed ×√2).

### Longitudinal stability (`stability.py`)

Positions are fractions of the mean aerodynamic chord (MAC), positive
aft. Neutral point from wing/tail contributions:

```
h_n = h_ac,w + V_H (a_t/a_w) (1 − dε/dα),   V_H = S_t·l_t/(S·c̄)
```

with finite-wing lift slopes `a = 2π AR/(AR+2)` per rad and downwash
gradient `dε/dα ≈ 0.35`. Static margin `SM = h_n − h_cg` must be
positive for static stability (typically 0.05–0.15 MAC). Approximate
modes: phugoid `ω ≈ √2 g/V` (Lanchester), damping `ζ ≈ 1/(√2 L/D)`;
short period `ω_sp ≈ √( −q S c̄ Cm_α / I_yy )` with
`Cm_α ≈ −a_w · SM` (pitch damping neglected — first estimate only).

### Take-off ground roll

RK4 integration of `m dv/dt = T − D − μ(W − L)`, `dx/dt = v`, from rest
to lift-off at `1.1 Vs`, with rolling-friction coefficient μ ≈ 0.02
(dry concrete; 0.05–0.10 grass) and a fixed ground-roll `CL`.

## Module structure

```
flight_dynamics_lab/
    atmosphere.py    ISA atmosphere, Mach/EAS/TAS
    aircraft.py      Aircraft dataclass, drag polar, stall speed, demo aircraft
    performance.py   glide, climb/ceiling, Breguet, turns, take-off roll
    stability.py     neutral point, static margin, phugoid/short period
    cli.py           argparse CLI (atmosphere/performance/turn/stability/plot)
    __main__.py      python -m flight_dynamics_lab
tests/
    test_atmosphere.py
    test_performance.py
    test_stability_cli.py
```

## Library use

```python
from flight_dynamics_lab import demo_aircraft, atmosphere
from flight_dynamics_lab import performance as perf

ac = demo_aircraft()
print(atmosphere(5000))                 # ISA state at 5 km
print(perf.best_glide(ac))              # CL*, (L/D)max, speed, sink
print(perf.turn_performance(ac, 60, 45))  # radius, rate, stall in turn
print(perf.breguet_range_jet(220, 1.8e-4, 16, 60000, 45000))  # metres
```

## Limitations

Point-mass, parabolic-polar, incompressible model: no compressibility
drag rise, no engine lapse with altitude, constant propeller efficiency,
no wind, no ground effect. Suitable for education and first estimates,
not for flight planning.

## References

- ICAO Doc 7488, *Manual of the ICAO Standard Atmosphere*; ISO 2533.
- J. D. Anderson, *Introduction to Flight* (performance, drag polar).
- W. F. Phillips, *Mechanics of Flight* (stability and modes).
- B. Etkin & L. D. Reid, *Dynamics of Flight*.
