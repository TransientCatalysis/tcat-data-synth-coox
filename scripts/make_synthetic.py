#!/usr/bin/env python3
"""Simulate the PRBS CO-oxidation datasets of this spoke from a known model.

    python scripts/make_synthetic.py            # rewrite every generated file
    python scripts/make_synthetic.py --check    # fail if a committed file would change

Everything under `canonical/`, `calibrations/`, `manifests/`, `samples/` and
`truth/` is written here and nowhere else, so the bytes, their checksums and the constants
that produced them cannot drift apart. Edit this script, never its outputs.

THE MODEL is the three-step Langmuir-Hinshelwood CO oxidation used as a synthetic
benchmark in Gusmao, Yu and Medford, "Parameter identifiability in inverse microkinetic
modeling: a synthetic multimodal benchmark" (in preparation): activation energies and
reaction energies in eV, an Eyring prefactor kB T / h on every step, reverse constants
from detailed balance. The energies are that paper's; nothing here was fitted to a
measurement.

THE EXPERIMENT is ours. That paper has no PRBS run, so the forcing, the feed and the
temperatures were chosen here: a differential (gradientless) reactor, CO switched between
two levels on a maximal-length shift-register sequence, oxygen in excess. The reactor
model does not deplete the gas, so the conditions are picked to keep conversion low and
the script refuses to write a run whose peak CO conversion exceeds `MAX_CONVERSION`.

THE MASS SPECTROMETER is invented. Each run is also written as RAW COUNTS: the count
rates a five-mass quadrupole would report, made by pushing the exact simulated mole
fractions forward through the sensor model `ms-relative-closure` (helium the internal
standard) and drawing Poisson counts. Its response factors, cracking fractions, gain,
drift and dwell time are round numbers chosen here; none describes an instrument.

The counts are a CANONICAL-layer dataset, like the spectra below. The data standard's
layers name the state of the container, not of the quantity: a tidy file with units and
uncertainty declared per channel is canonical whatever it holds, and raw quantities --
counts, single-beam intensities -- are exactly what the canonical layer is for. A raw-layer
record describes an instrument file as produced, and no instrument produced anything here.

THE INFRARED SPECTROMETER is invented too. The two runs at `IR_TEMPERATURE_K` are also
written as transient IR: single-beam spectra, one per second, of adsorbed CO in three
populations -- atop on terraces, atop on edge sites, bridge-bonded -- each a band whose
integrated area is one extinction scale times that population's coverage, on a drifting
baseline, with noise correlated along the wavenumber axis and between frames. How the
simulated CO* coverage splits into the three populations, the bands' positions, widths
and strengths, the baseline, the reference spectrum and the noise are chosen here and
describe no sample and no instrument.

PRECISION. Every float this script writes is written at 12 significant digits (`g12`),
and every quantity it writes is rounded to that precision BEFORE anything downstream is
computed from it, so the files never depend on the last bits of one machine's
arithmetic. `--check` therefore compares numbers to one unit in the twelfth significant
digit (and text exactly), and fails on any file in a generated directory that this
script does not write.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from tcat_data import ManifestEntry, make_artifact_id
from tcat_kinetics import integrate, mechanism, waveform
from tcat_kinetics.scale import physical_log10_scale
from tcat_spectra.container import SpectralArrays, channel_documents, read_spectra, write_spectra

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = (ROOT / ".standard-version").read_text().strip()
WHEN = "2026-11-11"

KB_EV = 8.617333262e-5          # eV / K
H_EV = 4.135667696e-15          # eV s

# --- the truth ------------------------------------------------------------------
STEPS = [
    ("CO + * -> CO*", "R1 CO adsorption", 0.0, -0.223),
    ("O2 + 2 * -> 2 O*", "R2 dissociative O2 adsorption", 0.981, -1.288),
    ("CO* + O* -> CO2 + 2 *", "R3 surface reaction, CO2 leaves directly", 0.75, -1.576),
]
CONSTANTS = ["k1", "k_1", "k2", "k_2", "k3", "k_3"]

# --- the experiment ---------------------------------------------------------------
DT = 0.05
TEMPERATURES_K = (440.0, 450.0, 460.0)
RUNS = (                         # (label, register seed, bit period in s)
    ("a", 1, 2.0),
    ("b", 5, 4.0),
)
REGISTER = 6                     # 63 bits per period
CO_LOW, CO_HIGH = 0.010, 0.030
O2_FEED = 0.10
MIXING_TAU_S = 1.0               # first-order smoothing of each switch
CATALYST_MASS_G = 0.005
SITE_DENSITY_UMOL_PER_G = 4.0
TOTAL_FLOW_SCCM = 100.0
SIGMA_CO2 = 5.0e-6               # mole fraction, constant
NOISE_SEED = 20261111
MAX_CONVERSION = 0.10

SAMPLE_ID = "SYNTH-LH3"
BATCH_ID = "SYNTH-LH3-batch1"

# --- the mass spectrometer: every number in this block is INVENTED -----------------
# Sensor model `ms-relative-closure` (tcat-tool-standard, sensor-models registry): the
# count rate of each mass is weighted by 1 / (relative response) and the weighted rates
# are normalised to sum to one, after two cracking corrections. Chosen because the
# carrier is already helium, which is that model's internal standard, and because it
# needs no analyser pressure, which a simulation could only make up. Round numbers,
# picked for this spoke; they are no instrument's values.
MS_INSTRUMENT = "SYNTH-MS-1"
MS_CHANNELS = (                  # (column prefix, species, m/z, relative response a)
    ("he", "He", 4, 0.5),
    ("co", "CO", 28, 1.0),
    ("o2", "O2", 32, 0.8),
    ("ar", "Ar", 40, 1.25),
    ("co2", "CO2", 44, 1.6),
)
MS_CRACKING = {
    "CO2->CO": 0.10,             # fraction of the m/z 44 rate that also appears on m/z 28
    "CO->CO2": 0.001,            # CO-tracking background on m/z 44, per unit corrected CO rate
}
MS_GAIN_CPS = 2.0e8              # counts/s per unit of (response x mole fraction)
MS_DRIFT_AMPLITUDE = 0.05        # the gain drifts by +/- 5% ...
MS_DRIFT_PERIOD_S = 90.0         # ... sinusoidally; a closure cancels it
MS_DWELL_S = 0.01                # per mass: five masses in one 50 ms scan
MS_NOISE_SEED = 20261112

# --- the infrared spectrometer: every number in this block is INVENTED ---------------
# Plausible for transient DRIFTS or transmission FTIR of CO on a supported metal, and
# taken from no file and no instrument. Three populations of adsorbed CO, each a
# pseudo-Voigt band whose integrated area is IR_EXTINCTION x that population's coverage
# (one extinction scale for every CO*, so the three areas add up to IR_EXTINCTION x the
# CO* coverage). How the coverage splits:
#   edge (atop on low-coordinated sites): IR_EDGE_SITES x [1 - (1 - theta)^2] -- a fixed
#       share of the sites that fills ahead of the terraces (twice the coverage at low
#       coverage, full at a full monolayer), standing in for stronger binding there;
#   bridge: IR_BRIDGE_SHARE x theta, a fixed share of the CO*;
#   terrace (atop on terraces): the rest.
# The terrace band moves to higher wavenumber with the total coverage (dipole coupling);
# the other two stay put. Widths do not change.
IR_INSTRUMENT = "SYNTH-IR-1"
IR_INSTRUMENT_MODEL = "SIMULATED: rapid-scan FTIR, 4 cm-1 resolution, one spectrum per second"
IR_TEMPERATURE_K = 450.0
IR_FRAME_PERIOD_S = 1.0          # one spectrum per second, taken at the frame's instant
IR_LEAD_IN_FRAMES = 24           # frames before t = 0: clean surface, the replicates the noise is read from
IR_WAVENUMBERS = (2190.0, 1790.0, 2.0)     # first, last, step in cm-1; descending, as exported
IR_EXTINCTION = 2.0              # integrated absorbance (cm-1) per monolayer of CO*, every population
IR_EDGE_SITES = 0.15             # share of all sites that are edge sites
IR_BRIDGE_SHARE = 0.10           # share of the CO* that is bridge-bonded
IR_BANDS = (                     # (population, centre at zero coverage, shift per monolayer, FWHM, eta)
    ("atop_terrace", 2058.0, 18.0, 24.0, 0.5),   # 2072 cm-1 at a coverage of 0.78
    ("atop_edge", 2034.0, 0.0, 30.0, 0.5),       # a shoulder on the terrace band's low side
    ("bridge", 1870.0, 0.0, 40.0, 0.5),          # weak and well separated
)
IR_REFERENCE = (0.62, 0.10, 2070.0, 400.0)  # I0 = a + b cos(pi (nu - nu0) / span)
IR_BASELINE_PIVOT = (1990.0, 200.0)         # u = (nu - 1990) / 200, -1 to 1 across the window
IR_BASELINE_OFFSET = (0.004, 0.006)         # absorbance: start, and growth over the run
IR_BASELINE_TILT = 0.003                    # absorbance per unit u, grown linearly over the run
IR_BASELINE_BOWL = 0.002                    # absorbance per u^2, constant
# The noise, in three parts:
#   detector noise: white per resolution element at 4 cm-1 resolution, so on the 2 cm-1
#       grid it is smoothed by the instrument line shape (a Gaussian of that FWHM) and
#       neighbouring points correlate (0.7 at one step); IR_SIGMA_INTENSITY per point;
#   throughput wander: each frame's intensity is multiplied by (1 + delta + gamma u), an
#       offset and a tilt that each follow an AR(1) process from frame to frame (sample
#       temperature, purge, source): smooth along the axis, correlated in time;
#   the reference: measured once with IR_REFERENCE_SCANS times the scans of a frame, so
#       its detector noise is IR_SIGMA_INTENSITY / sqrt(IR_REFERENCE_SCANS); every frame
#       shares it.
IR_RESOLUTION_CM1 = 4.0
IR_SIGMA_INTENSITY = 3.5e-4      # single-beam intensity, per point (2.1e-4 to 2.7e-4 in absorbance)
IR_WANDER_OFFSET_SD = 1.0e-3     # stationary sd of delta (fraction of the intensity)
IR_WANDER_TILT_SD = 5.0e-4       # stationary sd of gamma, per unit u
IR_WANDER_RHO = 0.9              # frame-to-frame correlation of both (an e-folding time of about 9.5 s)
IR_REFERENCE_SCANS = 16
IR_DECIMALS = 5                  # intensities are rounded as an export would print them
IR_NOISE_SEED = 20261113


#: Every generated float is written with this many significant digits, and every
#: quantity is rounded to it before anything is computed from it.
DIGITS = 12
#: The Newton certificate every integration must pass; truth.json records the
#: threshold and the verdict, not the residual (whose last digits are the machine's).
NEWTON_THRESHOLD = 1e-6


def g12(x) -> str:
    """A float as text at DIGITS significant digits."""
    return f"{float(x):.{DIGITS}g}"


def q12(x):
    """Round a float or an array to DIGITS significant digits (as a float or float array)."""
    if np.ndim(x) == 0:
        return float(g12(x))
    a = np.asarray(x, dtype=float)
    return np.array([float(g12(v)) for v in a.ravel()]).reshape(a.shape)


def environment() -> dict:
    """What wrote the committed files. `--check` reports a difference here and does not
    fail on it: the check is about the numbers, which do not depend on these versions
    at the stated precision; this says which versions produced the committed bytes."""
    import importlib
    import platform
    from importlib.metadata import version

    def of(distribution: str, module: str) -> str:
        # The module's own __version__ first: an editable install's metadata keeps the
        # version it was installed at, not the one its source now declares.
        return getattr(importlib.import_module(module), "__version__", None) or version(distribution)

    return {
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        **{dist: of(dist, mod) for dist, mod in (
            ("numpy", "numpy"), ("jax", "jax"), ("jaxlib", "jaxlib"), ("scipy", "scipy"),
            ("zarr", "zarr"), ("tcat-kinetics", "tcat_kinetics"), ("tcat-spectra", "tcat_spectra"),
            ("tcat-data-standard", "tcat_data"))},
    }


def log10_constants(temperature_K: float) -> np.ndarray:
    """log10 of (k1, k_1, k2, k_2, k3, k_3) at one temperature, per site, mole-fraction basis."""
    out = []
    for _eq, _name, ea, de in STEPS:
        ln_kf = np.log(KB_EV * temperature_K / H_EV) - ea / (KB_EV * temperature_K)
        out += [ln_kf, ln_kf + de / (KB_EV * temperature_K)]
    return np.asarray(out) / np.log(10.0)


def model_spec() -> dict:
    """The mechanism as a model-spec. Structure and bounds only: a spec is a hypothesis."""
    return {
        "schema_version": SCHEMA,
        "spec_id": "co-ox-3step-lh",
        "family": "microkinetic",
        "name": "CO oxidation, three-step Langmuir-Hinshelwood, fully reversible",
        "description": "Molecular CO adsorption, dissociative O2 adsorption on two sites, and a "
                       "surface reaction that releases CO2 directly. Six rate constants.",
        "parameter_transform": "log10",
        "mechanism": {
            "sites": [{"name": "*", "density": 1.0}],
            "gas": [{"name": "CO"}, {"name": "O2"}, {"name": "CO2"}],
            "adsorbates": [
                {"name": "CO*", "site": "*", "composition": {"C": 1, "O": 1}},
                {"name": "O*", "site": "*", "composition": {"O": 1}},
            ],
            "steps": [{"equation": eq, "name": name, "reversible": True}
                      for eq, name, _ea, _de in STEPS],
            "activity_basis": "mole_fraction",
            "gas_constant_J_per_mol_K": 8.314,
        },
        "free_parameters": [
            {"name": n, "units": "log10(1/s)" if "_" in n or n == "k3" else "log10(1/(mol_frac s))",
             "bounds": [-16.0, 14.0]} for n in CONSTANTS
        ],
        "reaction_system": "CO oxidation",
        "access_status": "public",
        "license": "CC-BY-4.0",
        "notes": "Bounds are wide on purpose: the Eyring adsorption constant is near 1e13 /s and "
                 "the reverse constants of the two strongly exothermic steps are near 1e-13 /s.",
    }


def protocol(temperature_K: float, seed: int, bit_period_s: float, n_samples: int) -> dict:
    return {
        "protocol": "prbs",
        "parameters": {
            "species": "CO", "low_mol_frac": CO_LOW, "high_mol_frac": CO_HIGH,
            "mixing_tau_s": MIXING_TAU_S,
            "waveform": {"form": "lfsr", "register_length": REGISTER,
                         "taps": waveform.default_taps(REGISTER), "seed": seed,
                         "bit_period_s": bit_period_s, "n_bits": 2 ** REGISTER - 1},
        },
        "base_conditions": {
            "temperature_K": temperature_K, "pressure_kPa": 101.325,
            "total_flow_sccm": TOTAL_FLOW_SCCM, "carrier": "He",
            "feed_mol_frac": {"O2": O2_FEED},
            "catalyst_mass_g": CATALYST_MASS_G,
            # The site density the simulation used, where the protocol schema gives it a
            # field, so a fit can compute the physical scale from the record
            # (tcat_kinetics.scale.record_log10_scale) instead of being told it.
            "bed": {"site_density_umol_per_g": SITE_DENSITY_UMOL_PER_G},
        },
        "time_base": {"dt_s": DT, "n_samples": n_samples,
                      "t0_absent_reason": "Simulated: there is no wall clock."},
        "notes": "SYNTHETIC. One full period of a maximal-length LFSR; register length, taps "
                 "and seed regenerate the waveform exactly.",
    }


def channels() -> dict:
    exact = {"kind": "none", "noise_model": {"family": "exact",
             "notes": "Simulated: the value is the one the model was driven with."}}
    out = {}
    for prefix, species, mz in (("co", "CO", 28), ("o2", "O2", 32), ("co2", "CO2", 44)):
        out[f"{prefix}_time_s"] = {"units": "s", "quantity": "time", "uncertainty": exact}
        out[f"{prefix}_frac"] = {
            "units": "1", "quantity": "mole_fraction", "mz": mz, "species": species,
            "time_column": f"{prefix}_time_s", "uncertainty": exact,
        }
    out["co2_frac"]["uncertainty"] = {
        "kind": "constant_sigma", "value": SIGMA_CO2,
        "noise_model": {"family": "gaussian_homoscedastic",
                        "notes": "Simulated: independent Gaussian noise of exactly this sigma "
                                 "was added to the model's CO2 trace. Not clipped at zero."},
    }
    return out


def generator_id(name: str, parameters: dict) -> str:
    """The `provenance` of a dataset this script wrote: a bare artifact id.

    The data standard accepts the record inline or as the id of a record, "so that a
    hand-authored dataset does not have to invent a tool run", and its template says a
    dataset with no tool run to record gives the bare id, made exactly this way. No
    conforming tool ran here and no instrument did; what produced the bytes is this
    script, named in the hashed parameters and in each record's notes.
    """
    return make_artifact_id(tool="raw", name=name, when=WHEN, tool_version="0",
                            inputs=[], parameters=parameters)


def ms_expected_rates(x: dict[str, np.ndarray], times: np.ndarray) -> dict[str, np.ndarray]:
    """Expected count rate of each mass (counts/s) for exact mole fractions `x`.

    The forward form of `ms-relative-closure`. With G the gain and a_s the response:

        r_He = G a_He x_He      r_O2 = G a_O2 x_O2      r_Ar = G a_Ar x_Ar
        CO*   = G a_CO x_CO                         (what CO itself puts on m/z 28)
        r_CO2 = G a_CO2 x_CO2 + f(CO->CO2) CO*      (signal plus the CO-tracking background)
        r_CO  = CO* + f(CO2->CO) r_CO2              (plus the CO2 fragment on m/z 28)

    The tool undoes the two cracking terms exactly. Its closure then sums the RAW m/z 44
    rate, background included, so every fraction it returns is the true one divided by
    1 + f(CO->CO2) a_CO x_CO / a_CO2: at most 2e-5 low here. That is the sensor model's
    documented property, not noise, and it is the only way the inversion is inexact.
    """
    a = {prefix: response for prefix, _species, _mz, response in MS_CHANNELS}
    gain = MS_GAIN_CPS * (1.0 + MS_DRIFT_AMPLITUDE * np.sin(2.0 * np.pi * times / MS_DRIFT_PERIOD_S))
    co_own = gain * a["co"] * x["co"]
    co2 = gain * a["co2"] * x["co2"] + MS_CRACKING["CO->CO2"] * co_own
    return {
        "he": gain * a["he"] * x["he"],
        "co": co_own + MS_CRACKING["CO2->CO"] * co2,
        "o2": gain * a["o2"] * x["o2"],
        "ar": gain * a["ar"] * x["ar"],
        "co2": co2,
    }


def ms_channels() -> dict:
    exact = {"kind": "none", "noise_model": {"family": "exact",
             "notes": "Simulated: every mass of a scan is stamped at the scan's start."}}
    out = {}
    for prefix, species, mz, _response in MS_CHANNELS:
        out[f"{prefix}_time_s"] = {"units": "s", "quantity": "time", "uncertainty": exact}
        out[f"{prefix}_cps"] = {
            "units": "counts/s", "quantity": "ion_count_rate", "mz": mz, "species": species,
            "time_column": f"{prefix}_time_s",
            "uncertainty": {"kind": "none", "noise_model": {
                "family": "counting", "parameters": {"dwell_s": MS_DWELL_S},
                "notes": "Simulated Poisson counts in one dwell, reported as a rate: the "
                         "standard deviation of a value is sqrt(rate / dwell_s). No sigma "
                         "column is carried because it follows from the value."}},
        }
    out["ar_cps"]["notes"] = ("No argon is fed. The channel is carried because the closure "
                              "sums over it, and it reads zero in every scan.")
    return out


def ms_calibrations() -> tuple[dict, dict]:
    """The two calibration records the raw counts are inverted with. INVENTED numbers."""
    instrument = {"model": "SIMULATED: five-mass quadrupole, pulse counting",
                  "identifier": MS_INSTRUMENT, "site": "simulation"}
    # Worded as first written ("the raw layer" means the raw counts): these records are
    # deposited in a store under their calibration_id, which does not cover their notes,
    # so the bytes of a record that keeps its id are left alone.
    invented = ("SYNTHETIC and INVENTED. No instrument was calibrated: these are the "
                "numbers scripts/make_synthetic.py generated the raw layer with, so "
                "applying them recovers the simulated mole fractions.")
    fragmentation = {
        "calibration_id": make_artifact_id(
            tool="cal", name="synth-ms1-fragmentation", when=WHEN, tool_version="0",
            inputs=[], parameters={"generator": "scripts/make_synthetic.py",
                                   "matrix": MS_CRACKING}),
        "schema_version": SCHEMA,
        "instrument": instrument,
        "kind": "ms_fragmentation",
        "owner": "nobody: a simulated instrument",
        "entries": [{
            "valid_from": f"{WHEN}T00:00:00Z",
            "matrix": dict(MS_CRACKING),
            "determined_from": [],
            "notes": "INVENTED round numbers. CO2->CO is the share of the m/z 44 rate that "
                     "appears on m/z 28; CO->CO2 is a CO-tracking background on m/z 44, "
                     "stored as a matrix entry because that is how the sensor model "
                     "ms-relative-closure reads it.",
        }],
        "access_status": "public",
        "license": "CC-BY-4.0",
        "notes": invented,
    }
    sensitivity = {
        "calibration_id": make_artifact_id(
            tool="cal", name="synth-ms1-sensitivity", when=WHEN, tool_version="0",
            inputs=[], parameters={"generator": "scripts/make_synthetic.py",
                                   "relative_response": {p: a for p, _s, _m, a in MS_CHANNELS}}),
        "schema_version": SCHEMA,
        "instrument": instrument,
        "kind": "ms_sensitivity",
        "owner": "nobody: a simulated instrument",
        "entries": [{
            "valid_from": f"{WHEN}T00:00:00Z",
            "channels": {
                f"{prefix}_frac": {
                    "sensitivity": 1.0 / response, "units": "1/(counts/s)",
                    "mz": mz, "species": species,
                    "notes": f"INVENTED. Relative response {response}; the sensitivity is "
                             "its reciprocal because a sensitivity multiplies the signal.",
                } for prefix, species, mz, response in MS_CHANNELS},
            "fragmentation_matrix_ref": f"art://{fragmentation['calibration_id']}",
            "determined_from": [],
            "notes": "INVENTED round numbers. Relative: under ms-relative-closure the "
                     "weighted rates are normalised to sum to one, so only the ratios "
                     "between channels matter and the gain cancels.",
        }],
        "access_status": "public",
        "license": "CC-BY-4.0",
        "notes": invented,
    }
    return sensitivity, fragmentation


def pseudo_voigt(nu: np.ndarray, centre: float, fwhm: float, eta: float) -> np.ndarray:
    """A unit-height pseudo-Voigt: eta x Gaussian + (1 - eta) x Lorentzian, one FWHM."""
    x = (nu - centre) / fwhm
    return eta * np.exp(-4.0 * np.log(2.0) * x ** 2) + (1.0 - eta) / (1.0 + 4.0 * x ** 2)


def pseudo_voigt_area(eta: float) -> float:
    """Integral of a unit-height, unit-FWHM pseudo-Voigt (1.3176 at eta = 0.5)."""
    return eta * np.sqrt(np.pi) / (2.0 * np.sqrt(np.log(2.0))) + (1.0 - eta) * np.pi / 2.0


def ir_wavenumbers() -> np.ndarray:
    first, last, step = IR_WAVENUMBERS
    return first - step * np.arange(int(round((first - last) / step)) + 1)


def ir_light() -> np.ndarray:
    """The spectrometer's single-beam spectrum with nothing on the surface: no noise."""
    a, b, nu0, span = IR_REFERENCE
    return a + b * np.cos(np.pi * (ir_wavenumbers() - nu0) / span)


def ir_detector_noise(rng: np.random.Generator, n_frames: int, sigma: float) -> np.ndarray:
    """Detector noise of `n_frames` spectra: white per resolution element, so on the
    sampled grid it is white noise smoothed by the instrument line shape (a Gaussian of
    FWHM IR_RESOLUTION_CM1), scaled back to `sigma` per point. Drawn past both ends of
    the window so its edges are smoothed like its middle."""
    step = IR_WAVENUMBERS[2]
    width = IR_RESOLUTION_CM1 / (2.0 * np.sqrt(2.0 * np.log(2.0))) / step   # in samples
    half = int(np.ceil(4.0 * width))
    kernel = np.exp(-0.5 * (np.arange(-half, half + 1) / width) ** 2)
    kernel /= np.sqrt(np.sum(kernel ** 2))                                   # unit variance out
    n = len(ir_wavenumbers())
    white = rng.normal(size=(n_frames, n + 2 * half))
    return sigma * np.stack([np.convolve(row, kernel, mode="valid") for row in white])


def ir_reference() -> np.ndarray:
    """The measured reference: the light, plus the detector noise of IR_REFERENCE_SCANS
    co-added frames, printed like every intensity. Shared by both runs."""
    rng = np.random.default_rng([IR_NOISE_SEED, 1000])
    noise = ir_detector_noise(rng, 1, IR_SIGMA_INTENSITY / np.sqrt(IR_REFERENCE_SCANS))[0]
    return np.round(ir_light() + noise, IR_DECIMALS)


def ir_ar1(rng: np.random.Generator, n: int, sd: float) -> np.ndarray:
    """A stationary AR(1) series of length n: correlation IR_WANDER_RHO from one frame to the next."""
    rho = IR_WANDER_RHO
    out = np.empty(n)
    out[0] = sd * rng.normal()
    for k in range(1, n):
        out[k] = rho * out[k - 1] + sd * np.sqrt(1.0 - rho ** 2) * rng.normal()
    return out


def ir_populations(theta: np.ndarray) -> dict[str, np.ndarray]:
    """How the CO* coverage splits into the three populations the bands belong to."""
    edge = IR_EDGE_SITES * (1.0 - (1.0 - theta) ** 2)
    bridge = IR_BRIDGE_SHARE * theta
    return {"atop_terrace": theta - edge - bridge, "atop_edge": edge, "bridge": bridge}


def ir_centre(band: tuple, theta: np.ndarray) -> np.ndarray:
    _name, centre0, shift, _fwhm, _eta = band
    return centre0 + shift * theta


def ir_frames(theta_co: np.ndarray, seed: list[int]) -> dict:
    """Everything about one run's frames: times, coverage, populations, band areas and
    centres, the throughput wander, and the single-beam spectra.

    Frame k is taken at t = (k - IR_LEAD_IN_FRAMES) x IR_FRAME_PERIOD_S. Before t = 0 the
    surface is clean (the simulation's initial state), so the lead-in frames are
    replicates of the bare baseline. Absorbance = the three bands + the baseline;
    intensity = light x 10^(-absorbance) x (1 + delta + gamma u) + detector noise, rounded.
    """
    every = int(round(IR_FRAME_PERIOD_S / DT))
    in_run = theta_co[::every]
    times = (np.arange(IR_LEAD_IN_FRAMES + len(in_run)) - IR_LEAD_IN_FRAMES) * IR_FRAME_PERIOD_S
    coverage = np.concatenate([np.zeros(IR_LEAD_IN_FRAMES), in_run])
    populations = ir_populations(coverage)
    nu = ir_wavenumbers()
    u = (nu - IR_BASELINE_PIVOT[0]) / IR_BASELINE_PIVOT[1]
    progress = np.arange(len(times)) / (len(times) - 1)
    absorbance = ((IR_BASELINE_OFFSET[0] + IR_BASELINE_OFFSET[1] * progress)[:, None]
                  + (IR_BASELINE_TILT * progress)[:, None] * u[None, :]
                  + IR_BASELINE_BOWL * u[None, :] ** 2)
    areas, centres = {}, {}
    for band in IR_BANDS:
        name, _c0, _shift, fwhm, eta = band
        areas[name] = IR_EXTINCTION * populations[name]
        centres[name] = ir_centre(band, coverage)
        height = areas[name] / (pseudo_voigt_area(eta) * fwhm)
        absorbance = absorbance + height[:, None] * pseudo_voigt(nu[None, :], centres[name][:, None], fwhm, eta)
    rng = np.random.default_rng(seed)
    offset = ir_ar1(rng, len(times), IR_WANDER_OFFSET_SD)
    tilt = ir_ar1(rng, len(times), IR_WANDER_TILT_SD)
    wander = 1.0 + offset[:, None] + tilt[:, None] * u[None, :]
    detector = ir_detector_noise(rng, len(times), IR_SIGMA_INTENSITY)
    intensity = np.round(ir_light()[None, :] * 10.0 ** (-absorbance) * wander + detector, IR_DECIMALS)
    return {"times": times, "coverage": coverage, "populations": populations, "areas": areas,
            "centres": centres, "offset": offset, "tilt": tilt, "intensity": intensity}


def ir_reference_csv() -> str:
    """The reference spectrum as the text tcat-calibrate-ir hashes to verify a container's."""
    return "wavenumber_cm-1,single_beam_intensity\n" + "".join(
        f"{w:.5f},{r:.5f}\n" for w, r in zip(ir_wavenumbers(), ir_reference()))


def ir_calibration() -> dict:
    """The ir_reference record: which background defines the absorbance. INVENTED."""
    import hashlib
    digest = hashlib.sha256(ir_reference_csv().encode()).hexdigest()
    return {
        "calibration_id": make_artifact_id(
            tool="cal", name="synth-ir1-reference", when=WHEN, tool_version="0", inputs=[],
            parameters={"generator": "scripts/make_synthetic.py", "reference_sha256": digest}),
        "schema_version": SCHEMA,
        "instrument": {"model": IR_INSTRUMENT_MODEL,
                       "identifier": IR_INSTRUMENT, "site": "simulation"},
        "kind": "ir_reference",
        "owner": "nobody: a simulated instrument",
        "entries": [{
            "valid_from": f"{WHEN}T00:00:00Z",
            "channels": {"reference_intensity": {
                "sensitivity": 1.0, "units": "1",
                "notes": "Not a coefficient: the absorbance is -log10 of the ratio to the "
                         "reference spectrum itself. A unit sensitivity fills the field the "
                         "schema requires of every entry."}},
            "determined_from": [],
            "notes": "INVENTED. The reference single-beam spectrum of the simulated "
                     "spectrometer, the same for both runs: a smooth curve plus the detector "
                     f"noise of {IR_REFERENCE_SCANS} co-added frames, printed to five decimals.",
        }],
        "access_status": "public",
        "license": "CC-BY-4.0",
        "notes": "SYNTHETIC and INVENTED. No background was measured: this record names the "
                 "reference spectrum scripts/make_synthetic.py generated the transient IR "
                 "datasets against. The same spectrum is the reference_intensity array of "
                 "each container; tcat-calibrate-ir checks that array against the checksum "
                 "under extensions.reference_file before it ratios.",
        "extensions": {"reference_file": {
            "path": "calibrations/synth-ir1-reference.csv", "sha256": digest,
            "layout": "header wavenumber_cm-1,single_beam_intensity; both printed to five decimals"}},
    }


def same_spectra(path: Path, arrays: SpectralArrays) -> bool:
    """Whether the container at `path` holds exactly these arrays and attributes.

    A container is compared by content, not by bytes: its compression is a library's
    choice, and a new release of that library must not make a correct file look stale.
    """
    if not path.exists():
        return False
    have = read_spectra(path)
    return (have.quantity == arrays.quantity and have.attrs == arrays.attrs
            and np.array_equal(have.wavenumber, arrays.wavenumber)
            and np.array_equal(have.values, arrays.values)
            and np.array_equal(have.frame, arrays.frame)
            and np.array_equal(have.reference, arrays.reference))


def build() -> dict[Path, str | SpectralArrays]:
    """Every generated file, as {path: text}, or {path: arrays} for a spectral container.
    Pure: nothing is written here."""
    files: dict[Path, str] = {}
    spec = model_spec()
    mech = mechanism.from_document(spec)
    assert list(mech.constant_names) == CONSTANTS, mech.constant_names
    _integrate, production = integrate.compile_integrator(mech)
    theta0 = integrate.clean_surface(mech)
    gas = {g: i for i, g in enumerate(mech.gas)}
    log10_scale = physical_log10_scale(CATALYST_MASS_G, SITE_DENSITY_UMOL_PER_G, TOTAL_FLOW_SCCM)
    rng = np.random.default_rng(NOISE_SEED)
    sensitivity, fragmentation = ms_calibrations()
    reference_record = ir_calibration()
    run_index = 0

    truth = {
        "what": "The constants every dataset in this spoke was simulated from.",
        "source": "Gusmao, Yu and Medford, 'Parameter identifiability in inverse microkinetic "
                  "modeling: a synthetic multimodal benchmark' (in preparation): three-step "
                  "Langmuir-Hinshelwood CO oxidation, energies from scaling relations. No "
                  "measurement entered these numbers.",
        "prefactor": "Eyring, kB T / h, on every forward step",
        "steps": [{"equation": eq, "name": name, "Ea_forward_eV": ea, "dE_eV": de}
                  for eq, name, ea, de in STEPS],
        "constant_order": CONSTANTS,
        "log10_scale": q12(log10_scale),
        "log10_scale_meaning": "log10 of sites per total molar flow (catalyst mass x site "
                               "density / flow); observed CO2 fraction = scale x rate per site",
        "site_density_umol_per_g": SITE_DENSITY_UMOL_PER_G,
        "sigma_co2_mol_frac": SIGMA_CO2,
        "noise_seed": NOISE_SEED,
        "solver": integrate.DEFAULT_SOLVER,
        "precision": f"every float in this spoke's generated files is written at {DIGITS} "
                     "significant digits; every quantity is rounded to that before anything "
                     "is computed from it (the feed before it is integrated, the coverage "
                     "before it is turned into spectra)",
        "newton_certificate": {"threshold": NEWTON_THRESHOLD,
                               "applies_to": "every integration: the outlet rate and the "
                                             "coverages of every run; a run is written only "
                                             "when its worst Newton residual is below it"},
        "per_temperature": {},
        "runs": {},
        "trajectories": {
            "what": "truth/trajectories/<dataset_id>.csv: the noise-free outlet CO2 fraction "
                    "and the coverages of the same integration, on the 50 ms grid, to twelve "
                    "significant figures. The CO and O2 fractions are exact in canonical/.",
            "columns": ["time_s", "co2_frac"] + [
                "theta_" + a.rstrip("*").lower() for a in mech.adsorbates],
        },
        "mass_spectrometer": {
            "what": "INVENTED. The forward model the raw counts (canonical/*-ms-raw.csv) "
                    "were generated with; the calibration records under calibrations/ carry the same "
                    "numbers. No instrument is described.",
            "sensor_model": "ms-relative-closure",
            "relative_response": {species: a for _p, species, _mz, a in MS_CHANNELS},
            "cracking": dict(MS_CRACKING),
            "gain_counts_per_s": MS_GAIN_CPS,
            "gain_drift_amplitude": MS_DRIFT_AMPLITUDE,
            "gain_drift_period_s": MS_DRIFT_PERIOD_S,
            "dwell_s": MS_DWELL_S,
            "noise": "Poisson counts in one dwell, independent per mass and per scan",
            "noise_seed": MS_NOISE_SEED,
            "closure_bias": "the tool's fractions are the true ones divided by "
                            "1 + cracking[CO->CO2] x response[CO] x x_CO / response[CO2]",
            "calibrations": {"ms_sensitivity": sensitivity["calibration_id"],
                             "ms_fragmentation": fragmentation["calibration_id"]},
        },
        "infrared": {
            "what": "INVENTED. What the transient IR datasets (canonical/*-ir.zarr.zip) were "
                    "generated with. No sample and no spectrometer is described.",
            "datasets": [],
            "frame_period_s": IR_FRAME_PERIOD_S,
            "lead_in_frames": IR_LEAD_IN_FRAMES,
            "frame_time": "time_s = (frame - lead_in_frames) x frame_period_s; coverage is "
                          "zero before t = 0 and the simulated CO* coverage at that instant after",
            "wavenumbers_cm1": {"first": IR_WAVENUMBERS[0], "last": IR_WAVENUMBERS[1],
                                "step": IR_WAVENUMBERS[2]},
            "extinction_cm1_per_monolayer": IR_EXTINCTION,
            "populations": {
                "what": "how the CO* coverage theta splits; the three add up to theta",
                "atop_edge": f"edge_sites x [1 - (1 - theta)^2], edge_sites = {IR_EDGE_SITES}: "
                             "a fixed share of the sites that fills ahead of the terraces",
                "bridge": f"bridge_share x theta, bridge_share = {IR_BRIDGE_SHARE}",
                "atop_terrace": "theta - atop_edge - bridge",
                "edge_sites": IR_EDGE_SITES, "bridge_share": IR_BRIDGE_SHARE,
            },
            "bands": [{"name": name, "species": "CO*", "population": name,
                       "centre_cm1": (f"{c0} + {shift} x theta" if shift else c0),
                       **({"centre_at_zero_coverage_cm1": c0,
                           "centre_shift_cm1_per_monolayer": shift} if shift else {}),
                       "fwhm_cm1": fwhm, "profile": "pseudo_voigt", "eta": eta,
                       "area_cm1": f"extinction_cm1_per_monolayer x theta_{name}"}
                      for name, c0, shift, fwhm, eta in IR_BANDS],
            "bands_note": "atop_terrace is the strong band and moves with the total coverage "
                          "(dipole coupling); atop_edge is a shoulder on its low-wavenumber "
                          "side; bridge is weak and well separated. Widths never change. Every "
                          "frame's populations, areas and the terrace band's centre are in "
                          "truth/ir-frames/<dataset_id>.csv.",
            "baseline": {"form": "offset + tilt x u + bowl x u^2, u = (nu - pivot) / scale; offset "
                                 "and tilt grow linearly from the first frame to the last",
                         "pivot_cm1": IR_BASELINE_PIVOT[0], "scale_cm1": IR_BASELINE_PIVOT[1],
                         "offset_start": IR_BASELINE_OFFSET[0], "offset_growth": IR_BASELINE_OFFSET[1],
                         "tilt_growth": IR_BASELINE_TILT, "bowl": IR_BASELINE_BOWL},
            "light": {"form": "a + b cos(pi (nu - nu0) / span): the single beam with nothing "
                              "adsorbed, before noise",
                      "a": IR_REFERENCE[0], "b": IR_REFERENCE[1], "nu0_cm1": IR_REFERENCE[2],
                      "span_cm1": IR_REFERENCE[3]},
            "noise": {
                "intensity": "light x 10^(-absorbance) x (1 + delta_t + gamma_t u) + detector noise, "
                             f"then rounded to {IR_DECIMALS} decimals",
                "detector": {"what": "white per resolution element, smoothed on the sampled grid by a "
                                     "Gaussian instrument line shape of FWHM resolution_cm1, scaled to "
                                     "sigma_intensity per point; independent between frames",
                             "resolution_cm1": IR_RESOLUTION_CM1,
                             "sigma_intensity": IR_SIGMA_INTENSITY},
                "throughput_wander": {"what": "delta_t (offset) and gamma_t (tilt, per unit u), each a "
                                              "stationary AR(1) series over frames; smooth along the "
                                              "axis, correlated in time. Every frame's values are in "
                                              "truth/ir-frames/<dataset_id>.csv",
                                      "offset_sd": IR_WANDER_OFFSET_SD, "tilt_sd": IR_WANDER_TILT_SD,
                                      "frame_to_frame_correlation": IR_WANDER_RHO},
                "reference": {"what": "the light plus the detector noise of reference_scans co-added "
                                      "frames (sigma_intensity / sqrt(reference_scans)), rounded like "
                                      "the frames; one reference for both runs",
                              "reference_scans": IR_REFERENCE_SCANS},
            },
            "printed_decimals": IR_DECIMALS,
            "noise_seed": IR_NOISE_SEED,
            "reference_calibration": reference_record["calibration_id"],
        },
    }

    for temperature in TEMPERATURES_K:
        log10k = log10_constants(temperature)
        truth["per_temperature"][f"{temperature:.0f}"] = {
            "log10_constants": dict(zip(CONSTANTS, map(q12, log10k))),
            "log10_K1": q12(log10k[0] - log10k[1]),
        }
        for label, seed, bit_period in RUNS:
            dataset_id = f"synth-coox-{temperature:.0f}k-{label}"
            n_grid = int(round((2 ** REGISTER - 1) * bit_period / DT))
            proto = protocol(temperature, seed, bit_period, n_grid)
            # The forcing is rounded BEFORE it is integrated, so the file's CO and O2 are
            # exactly what drove the model.
            y = q12(waveform.synthesize(mech, proto["parameters"], proto["base_conditions"], DT))
            rate, certificate = production(10.0 ** log10k, y, DT, theta0, "CO2",
                                           with_certificate=True)
            clean = q12(10.0 ** log10_scale * np.asarray(rate))
            certificate = float(certificate)
            if not (np.isfinite(clean).all() and certificate < NEWTON_THRESHOLD):
                sys.exit(f"{dataset_id}: the integration did not converge "
                         f"(worst Newton residual {certificate:.2e})")
            conversion = float(np.max(clean / y[:, gas["CO"]]))
            if conversion > MAX_CONVERSION:
                sys.exit(f"{dataset_id}: peak CO conversion {conversion:.1%} exceeds "
                         f"{MAX_CONVERSION:.0%}; the gradientless reactor does not apply")
            observed = clean + rng.normal(scale=SIGMA_CO2, size=n_grid)
            theta, theta_certificate = _integrate(10.0 ** log10k, y, DT, theta0)
            theta = q12(np.asarray(theta))
            if not (theta.shape == (n_grid, len(mech.adsorbates))
                    and float(theta_certificate) < NEWTON_THRESHOLD):
                sys.exit(f"{dataset_id}: the coverage trajectory did not converge")

            times = np.arange(n_grid) * DT
            lines = ["co_time_s,co_frac,o2_time_s,o2_frac,co2_time_s,co2_frac"]
            for i in range(n_grid):
                t = f"{times[i]:.3f}"
                lines.append(f"{t},{g12(y[i, gas['CO']])},{t},{g12(y[i, gas['O2']])},"
                             f"{t},{g12(observed[i])}")
            csv_rel = Path("canonical") / f"{dataset_id}.csv"
            files[csv_rel] = "\n".join(lines) + "\n"

            truth["runs"][dataset_id] = {
                "temperature_K": temperature, "lfsr_seed": seed, "bit_period_s": bit_period,
                "newton_certificate_passed": True,
                "peak_co_conversion": round(conversion, 5),
                "co2_mol_frac_min": q12(clean.min()), "co2_mol_frac_max": q12(clean.max()),
                "signal_to_noise_peak": round(float(clean.max() / SIGMA_CO2), 1),
            }
            lines = ["time_s,co2_frac," + ",".join(truth["trajectories"]["columns"][2:])]
            for i in range(n_grid):
                lines.append(f"{times[i]:.3f},{g12(clean[i])},"
                             + ",".join(g12(v) for v in theta[i]))
            files[Path("truth") / "trajectories" / f"{dataset_id}.csv"] = "\n".join(lines) + "\n"

            # -- raw counts: the same trajectory as a mass spectrometer would count it -----
            # The spectrometer sees what the mole-fraction file records: the feed CO and O2
            # (the gradientless reactor does not deplete them), the outlet CO2, and helium
            # as the balance. Its noise is drawn from its own generator, one per run, so
            # the mole-fraction file's Gaussian draws above are untouched.
            x = {"co": np.asarray(y[:, gas["CO"]], dtype=float),
                 "o2": np.asarray(y[:, gas["O2"]], dtype=float),
                 "co2": clean, "ar": np.zeros(n_grid)}
            x["he"] = 1.0 - x["co"] - x["o2"] - x["co2"]
            # Rounded before the draws, like every other quantity computed from the integration.
            expected = {k: q12(v) for k, v in ms_expected_rates(x, times).items()}
            ms_rng = np.random.default_rng([MS_NOISE_SEED, run_index])
            run_index += 1
            per_dwell = round(1.0 / MS_DWELL_S)
            counts = {prefix: ms_rng.poisson(expected[prefix] * MS_DWELL_S)
                      for prefix, _species, _mz, _a in MS_CHANNELS}
            raw_id = f"{dataset_id}-ms-raw"
            prefixes = [prefix for prefix, _species, _mz, _a in MS_CHANNELS]
            lines = [",".join(f"{p}_time_s,{p}_cps" for p in prefixes)]
            for i in range(n_grid):
                t = f"{times[i]:.3f}"
                lines.append(",".join(f"{t},{int(counts[p][i]) * per_dwell}" for p in prefixes))
            raw_rel = Path("canonical") / f"{raw_id}.csv"
            files[raw_rel] = "\n".join(lines) + "\n"
            files[Path("manifests") / f"{raw_id}.json"] = json.dumps({
                "schema_version": SCHEMA,
                "dataset_id": raw_id,
                "batch_id": BATCH_ID,
                "lineage_id": f"synth-coox-{temperature:.0f}k",
                # Canonical, not raw: a tidy file with units and uncertainty per channel.
                # It holds raw QUANTITIES, which is what the canonical layer is for, and it
                # is what tcat-ingest emits and tcat-calibrate-ms consumes.
                "layer": "canonical",
                "status": "ok",
                "autonomy_level": "A2",
                "measurement_type": "prbs_kinetics",
                "sample_id": SAMPLE_ID,
                "instrument": {"model": "SIMULATED: five-mass quadrupole, pulse counting",
                               "identifier": MS_INSTRUMENT, "site": "simulation"},
                "channels": ms_channels(),
                "files": [{"__FILE__": raw_rel.as_posix(), "rows": n_grid}],
                "protocol": proto,
                "time_base": {"kind": "per_channel", "dt_s": DT, "n_samples": n_grid,
                              "t0_absent_reason": "Simulated: there is no wall clock."},
                "reaction_system": "CO oxidation",
                "catalyst_family": "synthetic",
                "access_status": "public",
                "license": "CC-BY-4.0",
                "provenance": generator_id(
                    raw_id, {"generator": "scripts/make_synthetic.py",
                             "noise_seed": [MS_NOISE_SEED, run_index - 1]}),
                "notes": "SYNTHETIC, not a measurement, and the instrument is INVENTED. Count "
                         "rates a five-mass quadrupole would report for the run "
                         f"{dataset_id}: the exact simulated mole fractions (feed CO and O2, "
                         "outlet CO2, helium the balance) pushed forward through the sensor "
                         "model ms-relative-closure with the response factors and cracking "
                         "fractions of the two records under calibrations/, a gain that "
                         "drifts sinusoidally, and Poisson noise on the counts of each dwell. "
                         "Every constant is in truth/truth.json under mass_spectrometer. "
                         "Raw counts in a tidy file with units and uncertainty per channel: "
                         "the canonical layer, which holds raw quantities. "
                         f"This is not the source of canonical/{dataset_id}.csv, whose "
                         "CO2 channel carries Gaussian noise drawn separately; both come "
                         "from one integration. Ingest it with tcat-ingest --converter csv "
                         "and calibrate it with tcat-calibrate-ms and "
                         "sensor_model=ms-relative-closure.",
            }, indent=2) + "\n"

            # -- transient IR: the CO* coverage of the same trajectory as three band areas ---
            if temperature == IR_TEMPERATURE_K:
                ir_id = f"{dataset_id}-ir"
                seed_ir = [IR_NOISE_SEED, len(truth["infrared"]["datasets"])]
                assert mech.adsorbates[0] == "CO*", mech.adsorbates
                frames = ir_frames(theta[:, 0], seed_ir)
                arrays = SpectralArrays(
                    ir_wavenumbers(), frames["intensity"], "single_beam_intensity",
                    reference=ir_reference(),
                    attrs={"quantisation_step": 10.0 ** -IR_DECIMALS,
                           "frame_period_s": IR_FRAME_PERIOD_S, "lead_in_frames": IR_LEAD_IN_FRAMES,
                           "synthetic": True})
                ir_rel = Path("canonical") / f"{ir_id}.zarr.zip"
                files[ir_rel] = arrays
                truth["infrared"]["datasets"].append(ir_id)
                names = [band[0] for band in IR_BANDS]
                lines = [",".join(["frame", "time_s", "theta_co"]
                                  + [f"theta_{n}" for n in names] + [f"area_{n}_cm1" for n in names]
                                  + ["centre_atop_terrace_cm1", "throughput_offset", "throughput_tilt"])]
                for k in range(len(frames["times"])):
                    lines.append(",".join(
                        [str(k), f"{frames['times'][k]:.3f}", g12(frames["coverage"][k])]
                        + [g12(frames["populations"][n][k]) for n in names]
                        + [g12(frames["areas"][n][k]) for n in names]
                        + [g12(frames["centres"]["atop_terrace"][k]),
                           g12(frames["offset"][k]), g12(frames["tilt"][k])]))
                files[Path("truth") / "ir-frames" / f"{ir_id}.csv"] = "\n".join(lines) + "\n"
                ir_channels = channel_documents(
                    arrays,
                    uncertainty={"kind": "constant_sigma", "value": IR_SIGMA_INTENSITY,
                                 "noise_model": {
                                     "family": "gaussian_homoscedastic",
                                     "parameters": {"sigma": IR_SIGMA_INTENSITY,
                                                    "resolution_cm1": IR_RESOLUTION_CM1,
                                                    "throughput_offset_sd": IR_WANDER_OFFSET_SD,
                                                    "throughput_tilt_sd": IR_WANDER_TILT_SD,
                                                    "throughput_frame_correlation": IR_WANDER_RHO},
                                     "notes": "Simulated. The sigma is the detector noise per point: "
                                              "Gaussian, independent between frames, and correlated "
                                              "between neighbouring wavenumbers by the instrument line "
                                              "shape (resolution_cm1). On top of it, and NOT in this "
                                              "sigma, each frame's intensity is multiplied by "
                                              "(1 + offset + tilt x u), two AR(1) series correlated "
                                              "from frame to frame. Rounded to five decimals."}},
                    notes="SYNTHETIC single-beam spectra, one per frame.")
                ir_channels["reference_intensity"]["uncertainty"] = {
                    "kind": "none", "noise_model": {
                        "family": "gaussian_homoscedastic",
                        "parameters": {"sigma": q12(IR_SIGMA_INTENSITY / np.sqrt(IR_REFERENCE_SCANS)),
                                       "resolution_cm1": IR_RESOLUTION_CM1},
                        "notes": f"Simulated: the detector noise of {IR_REFERENCE_SCANS} co-added "
                                 "frames, correlated along the axis like theirs, rounded to five "
                                 "decimals. One draw, shared by every frame and by both runs, so "
                                 "it enters every absorbance identically."}}
                files[Path("manifests") / f"{ir_id}.json"] = json.dumps({
                    "schema_version": SCHEMA,
                    "dataset_id": ir_id,
                    "batch_id": BATCH_ID,
                    "lineage_id": f"synth-coox-{temperature:.0f}k",
                    "layer": "canonical",
                    "status": "ok",
                    "autonomy_level": "A2",
                    "measurement_type": "ir_transient",
                    "sample_id": SAMPLE_ID,
                    "instrument": {"model": IR_INSTRUMENT_MODEL,
                                   "identifier": IR_INSTRUMENT, "site": "simulation"},
                    "channels": ir_channels,
                    "files": [{"__FILE__": ir_rel.as_posix(), "format": "zarr",
                               "media_type": "application/zip", "shape": list(arrays.shape)}],
                    "protocol": proto,
                    "time_base": {"dt_s": IR_FRAME_PERIOD_S, "n_samples": int(arrays.shape[0]),
                                  "t0_absent_reason": "Simulated: there is no wall clock."},
                    "reaction_system": "CO oxidation",
                    "catalyst_family": "synthetic",
                    "access_status": "public",
                    "license": "CC-BY-4.0",
                    "provenance": generator_id(
                        ir_id, {"generator": "scripts/make_synthetic.py", "noise_seed": seed_ir}),
                    "notes": "SYNTHETIC, not a measurement, and the spectrometer is INVENTED. "
                             f"Transient IR of the run {dataset_id}: one single-beam spectrum per "
                             "second holding three bands of adsorbed CO -- atop on terraces "
                             "(strong, moving with coverage), atop on edge sites (a shoulder on its "
                             "low side) and bridge-bonded (weak, well separated) -- whose areas are "
                             "one extinction scale times each population's share of the simulated "
                             "CO* coverage, on a drifting baseline, with detector noise correlated "
                             "along the axis and a throughput wander correlated between frames. "
                             "The bands, the populations, the baseline, the reference spectrum "
                             "and the noise are in truth/truth.json under infrared; the coverage, "
                             "populations, band areas, terrace-band centre and throughput wander "
                             f"of every frame are in truth/ir-frames/{ir_id}.csv. "
                             f"The first {IR_LEAD_IN_FRAMES} frames precede t = 0, with a clean "
                             "surface; frame time is (frame - lead_in_frames) x frame_period_s, "
                             "both attributes of the container. There is no instrument export "
                             "behind the container: it is written directly in the layout "
                             "tcat-spectra reads. Ingest it with tcat-ingest --converter "
                             "ir-spectra.",
                    "extensions": {"ir": {"frame_period_s": IR_FRAME_PERIOD_S,
                                          "lead_in_frames": IR_LEAD_IN_FRAMES,
                                          "truth": f"truth/ir-frames/{ir_id}.csv"}},
                }, indent=2) + "\n"

            files[Path("manifests") / f"{dataset_id}.json"] = json.dumps({
                "schema_version": SCHEMA,
                "dataset_id": dataset_id,
                "batch_id": BATCH_ID,
                "lineage_id": f"synth-coox-{temperature:.0f}k",
                "layer": "canonical",
                "status": "ok",
                "autonomy_level": "A2",
                "measurement_type": "prbs_kinetics",
                "sample_id": SAMPLE_ID,
                "instrument": {"model": "SIMULATED: tcat-kinetics gradientless reactor",
                               "identifier": "SYNTH-DIFFERENTIAL-1", "site": "simulation"},
                "channels": channels(),
                "files": [{"__FILE__": csv_rel.as_posix(), "rows": n_grid}],
                "protocol": proto,
                "time_base": {"kind": "per_channel", "dt_s": DT, "n_samples": n_grid,
                              "t0_absent_reason": "Simulated: there is no wall clock."},
                "reaction_system": "CO oxidation",
                "catalyst_family": "synthetic",
                "access_status": "public",
                "license": "CC-BY-4.0",
                "provenance": generator_id(
                    dataset_id, {"generator": "scripts/make_synthetic.py",
                                 "noise_seed": NOISE_SEED}),
                "notes": "SYNTHETIC, not a measurement. Simulated by scripts/make_synthetic.py "
                         "from the constants in truth/truth.json, with Gaussian noise on the "
                         "CO2 channel only; the CO and O2 channels are the exact forcing. The "
                         "surface starts clean at t = 0.",
            }, indent=2) + "\n"

    for record in (sensitivity, fragmentation, reference_record):
        files[Path("calibrations") / f"{record['calibration_id']}.json"] = (
            json.dumps(record, indent=2) + "\n")
    files[Path("calibrations") / "synth-ir1-reference.csv"] = ir_reference_csv()
    truth["generator_environment"] = environment()
    files[Path("truth") / "truth.json"] = json.dumps(truth, indent=2) + "\n"
    files[Path("truth") / "model-spec-co-ox-3step-lh.json"] = json.dumps(spec, indent=2) + "\n"
    files[Path("samples") / f"{SAMPLE_ID}.json"] = json.dumps({
        "schema_version": SCHEMA,
        "sample_id": SAMPLE_ID,
        "status": "ok",
        "catalyst_family": "synthetic",
        "identifiers": {"formula": "none"},
        "batch_id": BATCH_ID,
        "properties": {"site_density": {
            "value": SITE_DENSITY_UMOL_PER_G, "units": "umol/g",
            "method": "assigned: the value the simulation used"}},
        "access_status": "public",
        "license": "CC-BY-4.0",
        "notes": "SYNTHETIC. There is no material: this record names the model catalyst the "
                 "datasets were simulated for, so that they share a sample_id and a batch_id "
                 "the way measurements on one charge would.",
    }, indent=2) + "\n"
    return files


#: The directories this script writes, and the only files in them it does not write.
GENERATED_DIRS = ("canonical", "calibrations", "manifests", "samples", "truth")
NOT_GENERATED: frozenset[str] = frozenset()


def orphans(files) -> list[str]:
    """Files under a generated directory that this script does not write. A file left
    behind by an older generator (a renamed dataset, a changed calibration id) would
    otherwise sit beside the current ones, be validated, and look current."""
    wanted = {rel.as_posix() for rel in files}
    found = []
    for top in GENERATED_DIRS:
        for path in sorted((ROOT / top).rglob("*")):
            rel = path.relative_to(ROOT).as_posix()
            if path.is_file() and rel not in wanted and rel not in NOT_GENERATED:
                found.append(rel)
    return found


def _same_number(a: str, b: str) -> bool:
    """Equal text, or two floats within one unit in the DIGITS-th significant digit: the
    most a different machine's last bits can move a value rounded to DIGITS digits."""
    if a == b:
        return True
    try:
        x, y = float(a), float(b)
    except ValueError:
        return False
    scale = max(abs(x), abs(y))
    if scale == 0.0:
        return True
    unit = 10.0 ** (np.floor(np.log10(scale)) - (DIGITS - 1))
    return abs(x - y) <= 1.0001 * unit


def _same_csv(old: str, new: str) -> bool:
    a, b = old.splitlines(), new.splitlines()
    if len(a) != len(b) or a[:1] != b[:1]:
        return False
    for la, lb in zip(a[1:], b[1:]):
        fa, fb = la.split(","), lb.split(",")
        if len(fa) != len(fb) or not all(_same_number(x, y) for x, y in zip(fa, fb)):
            return False
    return True


def _same_json(a, b) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_json(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same_json(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float):
        return _same_number(repr(a), repr(b))
    return type(a) is type(b) and a == b


def same_text(rel: Path, old: str, new: str) -> tuple[bool, str]:
    """(current?, how). Exact text is current. Otherwise a CSV or JSON file is current
    when it differs only in numbers, each within one unit in the last written digit;
    truth.json's `generator_environment` is reported and never compared, because it
    names the versions that wrote the committed files, not what they contain."""
    if old == new:
        return True, "exact"
    if rel.suffix == ".csv":
        return _same_csv(old, new), "last digit"
    if rel.suffix == ".json":
        try:
            a, b = json.loads(old), json.loads(new)
        except json.JSONDecodeError:
            return False, ""
        note = ""
        if rel.as_posix() == "truth/truth.json":
            ea, eb = a.pop("generator_environment", None), b.pop("generator_environment", None)
            if ea != eb:
                note = f"written under {ea}, checked under {eb}"
        return _same_json(a, b), note or "last digit"
    return False, ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true",
                    help="write nothing; exit 1 if a committed file differs from what would be "
                         "written (numbers to one unit in the twelfth significant digit), or if "
                         "a generated directory holds a file this script does not write")
    args = ap.parse_args()
    files = build()
    # The manifests cite the data files' bytes, so the data files are settled first. Under
    # --check a manifest is computed from the COMMITTED data file, so a data file that is
    # current to the last digit but not byte-identical still checks its own manifest.
    stale, notes = [], []
    for rel, text in sorted(files.items(), key=lambda kv: kv[0].parts[0] == "manifests"):
        path = ROOT / rel
        if isinstance(text, SpectralArrays):
            if not same_spectra(path, text):
                if args.check:
                    stale.append(rel.as_posix())
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    write_spectra(path, text)
            continue
        if rel.parts[0] == "manifests":
            doc = json.loads(text)
            entry = doc["files"][0]
            csv = ROOT / entry.pop("__FILE__")
            if not args.check or csv.exists():
                doc["files"] = [{**ManifestEntry.from_file(csv, repo_root=ROOT).to_dict(),
                                 "media_type": "text/csv", **entry}]
            text = json.dumps(doc, indent=2) + "\n"
        if args.check:
            if not path.exists():
                stale.append(rel.as_posix())
                continue
            current, how = same_text(rel, path.read_text(), text)
            if not current:
                stale.append(rel.as_posix())
            elif how != "exact":
                notes.append(f"{rel.as_posix()}: {how}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
    extra = orphans(files)
    for note in notes:
        print(f"note: {note}", file=sys.stderr)
    if args.check:
        problems = ([f"out of date: {s}" for s in stale]
                    + [f"not written by this script: {o}" for o in extra])
        if problems:
            sys.exit("generated files are out of date; run scripts/make_synthetic.py "
                     "(and delete any file it does not write):\n  " + "\n  ".join(problems))
        print(f"{len(files)} generated files are current; no other files in "
              + ", ".join(f"{d}/" for d in GENERATED_DIRS))
    else:
        print(f"wrote {len(files)} files")
        if extra:
            sys.exit("these files sit in generated directories and this script does not write "
                     "them; delete them or have the script write them:\n  " + "\n  ".join(extra))


if __name__ == "__main__":
    main()
