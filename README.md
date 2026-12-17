# tcat-data-synth-coox

Synthetic PRBS CO-oxidation data, simulated from a known three-step microkinetic model.
A tcat data spoke with **no measurements in it**: every byte is written by one script
from constants recorded beside the data, so a fit can be checked against the truth.

It exists so that anyone can run the tcat tools end to end without access to anyone's
experimental data. The worked analysis is in
[`tcat-campaign-synth-coox`](https://github.com/TransientCatalysis/tcat-campaign-synth-coox).

## What is here

| Path | What |
|---|---|
| `manifests/synth-coox-<T>k-<a\|b>.json` | Six dataset records: 440, 450 and 460 K, two PRBS runs each. Each states the catalyst mass, flow and site density the simulation used, so a fit can compute the physical scale from the record |
| `canonical/*.csv` | The traces: CO and O2 feed (exact) and outlet CO2 (with noise), in mole fractions |
| `manifests/synth-coox-<T>k-<a\|b>-ms-raw.json` | Six more dataset records: the same runs as a mass spectrometer would count them |
| `canonical/*-ms-raw.csv` | Count rates of five masses (He, CO, O2, Ar, CO2) in counts/s, with counting noise |
| `calibrations/cal-synth-ms1-*.json` | The sensitivity and cracking records that turn those counts back into mole fractions |
| `manifests/synth-coox-450k-<a\|b>-ir.json` | Two more dataset records, `measurement_type: ir_transient`: the 450 K runs as transient IR |
| `canonical/*-ir.zarr.zip` | Single-beam spectra, frames × wavenumbers, with the reference spectrum, in the container `tcat-spectra` reads |
| `calibrations/cal-synth-ir1-reference-*.json`, `synth-ir1-reference.csv` | The reference-spectrum record that defines the absorbance, and the spectrum it cites by checksum |
| `samples/SYNTH-LH3.json` | The model catalyst the runs share |
| `truth/truth.json` | The energies, the constants at each temperature, the scale and the noise that produced the data, and the invented instrument |
| `truth/trajectories/*.csv` | Per run, the noise-free outlet CO2 fraction and the coverages of CO* and O* |
| `truth/ir-frames/*.csv` | Per IR frame: its time, the CO* coverage, how it splits into the three adsorbed-CO populations, each band's area, the strong band's centre, and the throughput wander |
| `truth/model-spec-co-ox-3step-lh.json` | The mechanism as a `model-spec` |
| `scripts/make_synthetic.py` | The generator, and the only writer of every directory above. `--check` fails if a committed file would change or a file it does not write is present |

## The model

Three reversible steps on one site type, with an Eyring prefactor `kB T / h` and reverse
constants from detailed balance:

| Step | Reaction | Ea forward (eV) | dE (eV) |
|---|---|---|---|
| R1 | CO + * ⇌ CO* | 0 | −0.223 |
| R2 | O2 + 2* ⇌ 2 O* | 0.981 | −1.288 |
| R3 | CO* + O* ⇌ CO2 + 2* | 0.75 | −1.576 |

The energies are those of the synthetic CO-oxidation benchmark in Gusmão, Yu and Medford,
*Parameter identifiability in inverse microkinetic modeling: a synthetic multimodal
benchmark* (in preparation). They come from scaling relations, not from a fit to data.

## The experiment

That paper has no PRBS experiment; the conditions here were chosen for this spoke.

- Differential (gradientless) reactor: the catalyst sees the feed composition.
- CO switched between 1% and 3% on a 63-bit maximal-length sequence, each switch smoothed
  with a 1 s first-order lag; O2 at 10%; balance He; 50 ms sampling.
- Run `a` uses 2 s bits (126 s), run `b` 4 s bits (252 s), with different register seeds.
- 5 mg of catalyst at 4 µmol sites/g in 100 sccm, which sets the scale between the rate
  per site and the outlet CO2 fraction to 10^−3.57. Each record states all three
  (`protocol.base_conditions.catalyst_mass_g`, `.total_flow_sccm` and
  `.bed.site_density_umol_per_g`), so a fit can take that scale from the record.
- Gaussian noise of 5e-6 mole fraction on CO2 only. Peak signal-to-noise is 27 at 440 K,
  61 at 450 K and 129 at 460 K.
- Peak CO conversion is 1.4%, 3.0% and 6.5%. The generator refuses any run above 10%,
  because the reactor model does not deplete the gas.

## The raw mass-spectrometer counts

Each run is also written as the count rates a five-mass quadrupole would report, so that
`tcat-calibrate-ms` has something to calibrate and its output can be checked. The exact
simulated fractions (feed CO and O2, outlet CO2, helium the balance) are pushed forward
through the sensor model `ms-relative-closure` and Poisson counts are drawn.

These records are `layer: canonical`, and the files sit in `canonical/`. "Raw" describes the
quantity, not the layer: the data standard's layers name the state of the container, and a
tidy file with units and uncertainty declared per channel is canonical whatever it holds. Raw
quantities are what the canonical layer is for, and it is the layer `tcat-ingest` emits and
`tcat-calibrate-ms` consumes (both refuse a `layer: raw` record). A raw-layer record would
describe an instrument file as produced, and no instrument produced anything here.

That sensor model was chosen for two reasons. Helium is already the carrier here and is
the model's internal standard. And it needs no analyser pressure, which a simulation
could only make up; the other implemented model, `ms-deconvolved-linear`, divides the
oxygen channel by one.

**The instrument is invented.** None of these numbers describes a real mass spectrometer:

| Invented constant | Value | Where it is recorded |
|---|---|---|
| Relative response of He, CO, O2, Ar, CO2 | 0.5, 1.0, 0.8, 1.25, 1.6 | the `ms_sensitivity` record (as reciprocals) and `truth.json` |
| CO2 fragment on m/z 28 (`CO2->CO`) | 0.10 | the `ms_fragmentation` record and `truth.json` |
| CO-tracking background on m/z 44 (`CO->CO2`) | 0.001 | the `ms_fragmentation` record and `truth.json` |
| Gain | 2e8 counts/s per unit of response × fraction | `truth.json` |
| Gain drift | ±5%, sinusoidal, 90 s period | `truth.json` |
| Dwell per mass | 10 ms (five masses in one 50 ms scan) | `truth.json` and each count channel's noise model |

- The gain is far higher than a pulse-counting detector sustains. It was set so that the
  counting noise on CO2 is close to the Gaussian noise of the mole-fraction files.
- The gain drift is there to show what an internal standard is for: it cancels.
- No argon is fed. The sensor model sums over an argon channel, so one is carried and
  reads zero.
- All five masses of a scan carry the same time stamp. A real quadrupole visits them in
  turn; that stagger is not simulated.
- The spectrometer sees what the mole-fraction files record: the feed CO and O2 and the
  outlet CO2. The reactor model does not deplete the gas.

The mole-fraction files under `canonical/` are **not** the calibration of these counts. Both
come from one integration, with noise drawn separately: Gaussian on CO2 there, Poisson on
every mass here.

Calibrating the counts with the two records recovers the exact fractions to the counting
noise: the rms error of CO2 is 5e-6 to 1e-5 mole fraction over the six runs, 0.99 to 1.01
times what Poisson statistics predict. One systematic is exact and known: the closure
sums the raw m/z 44 rate, so every fraction is low by a factor of at most 1 + 2e-5. The
worked check is notebook 3 of the campaign.

## The transient IR spectra

The two runs at 450 K are also written as transient infrared spectra, so that
`tcat-calibrate-ir` and `tcat-peaks-ir` have something to work on and their output can be
checked. One single-beam spectrum per second, 2190 to 1790 cm⁻¹; the 24 frames before
t = 0 show the clean surface, and are the replicates a noise estimate is read from.

The layer is built to be a fair test of band discovery, not an easy one: a strong band,
a shoulder on it, a weak band elsewhere, a baseline that drifts, and noise that is
correlated along the wavenumber axis and between frames.

**Three bands of adsorbed CO.** The simulated CO* coverage θ is split into three
populations, and each population has one band whose integrated area is the same
extinction scale times that population's coverage, so the three areas add up to the scale
times θ:

| Band | Population | Centre (cm⁻¹) | FWHM (cm⁻¹) | Coverage |
|---|---|---|---|---|
| strong | CO atop on terrace sites | 2058 + 18 θ (2072 at θ = 0.78) | 24 | θ − edge − bridge |
| shoulder | CO atop on edge sites | 2034 | 30 | 0.15 × [1 − (1 − θ)²] |
| weak | bridge-bonded CO | 1870 | 40 | 0.10 × θ |

- The edge sites are a fixed 15% of the sites and fill ahead of the terraces: their
  occupancy is 1 − (1 − θ)², twice the coverage at low coverage and full at a monolayer.
  That stands in for stronger binding at low-coordinated sites in the simplest form that
  saturates. During a run (θ between 0.76 and 0.90) the shoulder's area barely moves
  (5%) while the strong band's moves by 23%, so the two are not proportional to each
  other.
- The strong band moves to higher wavenumber with the coverage, by 18 cm⁻¹ per
  monolayer, as dipole coupling moves a real atop-CO band; 2.6 cm⁻¹ over a run.
  The band fit fits each band's centre per frame, so the shift is recoverable. The other
  two bands stay put, and no band changes width.
- During a run the shoulder holds 22-26% of the strong band's area and the weak band
  14%; their peak heights are 20% and 8% of the strong band's. The shoulder sits
  38 cm⁻¹ below the strong band and is only partly resolved: in the mean spectrum the
  dip between them is 2% of the strong band's height.

**The noise**, in three parts, at levels chosen to be of the order of a rapid-scan
DRIFTS or transmission experiment at 4 cm⁻¹ resolution and one spectrum per second
(invented, but plausible; no number here was read from a measurement):

- *Detector noise*, white per resolution element. On the 2 cm⁻¹ grid it is smoothed by
  the instrument line shape (a Gaussian of 4 cm⁻¹ FWHM), so neighbouring points correlate
  by 0.70 and points two apart by 0.25. Its standard deviation is 3.5e-4 of the
  single-beam intensity per point, 2.1e-4 to 2.7e-4 in absorbance across the window.
  Independent between frames.
- *Throughput wander*: each frame's intensity is multiplied by (1 + δ + γ u), u running
  from −1 to 1 across the window. The offset δ and the tilt γ each follow an AR(1) series
  from frame to frame (correlation 0.9, an e-folding time of about 9.5 s; standard
  deviations 1e-3 and 5e-4) -- the slow, smooth changes that sample temperature, purge and
  source bring. It is smooth along the axis and correlated in time, so a noise estimate
  from differences of consecutive frames sees only a little of it.
- *The reference* is measured once, with 16 times the scans of a frame: the same detector
  noise at a quarter of the level, shared by every frame of both runs.

Every number is rounded to five decimals, as an export would print it.

**The sample's spectrum and the spectrometer are invented.** None of these numbers was
measured, and none is taken from a real catalyst or instrument:

| Invented constant | Value |
|---|---|
| Extinction scale (every population) | 2.0 cm⁻¹ of integrated absorbance per monolayer |
| Edge-site share; bridge share of the CO* | 0.15 of the sites; 0.10 of the CO* |
| Strong band | 2058 + 18 θ cm⁻¹, FWHM 24 cm⁻¹ |
| Shoulder | 2034 cm⁻¹, FWHM 30 cm⁻¹ |
| Weak band | 1870 cm⁻¹, FWHM 40 cm⁻¹ |
| Band shape | pseudo-Voigt, half Gaussian and half Lorentzian, for every band |
| Baseline | 0.004 rising to 0.010 absorbance, a tilt growing to 0.003 and a bowl of 0.002, with u = (ν − 1990)/200 |
| Light (no sample, no noise) | 0.62 + 0.10 cos(π (ν − 2070) / 400) |
| Detector noise | 3.5e-4 of the intensity per point; 4 cm⁻¹ Gaussian line shape |
| Throughput wander | offset sd 1e-3, tilt sd 5e-4, frame-to-frame correlation 0.9 |
| Reference | 16 times the scans of a frame |
| Window and sampling | 2190 to 1790 cm⁻¹ in steps of 2 cm⁻¹; one frame per second, taken at the frame's instant; five decimals |

All of them are recorded in `truth/truth.json` under `infrared`, the generator's
constants block carries each with its reason, and each dataset record and the
calibration record say they are invented. Every frame's populations, band areas,
strong-band centre and throughput wander are in `truth/ir-frames/`.

There is no instrument export behind the containers. A measured spoke converts one into
this container; here the generator writes the container directly, and compares it by
content, not by bytes, when it checks. `tcat-ingest --converter ir-spectra` then checks the
container's structure against the dataset record and copies it into a store.

Measured with the tools as of 2026-11-12 (ingest, absorbance, `tcat-peaks-ir` with its
defaults, then the band fit with its default `joint-spline` baseline), on both runs.
Discovery under the default prominence floor (a fraction of the median saliency) passes
eight candidates, the three bands and five noise peaks, and the default `count=bic` keeps
exactly the three bands. With the floor a fraction of the largest saliency
(`prominence_reference=max`) only the strong band passes on run a, and the strong band and
a broad feature near the weak band on run b; the shoulder is never a candidate, so no count
rule can add it. With the three bands found, over the frames of the run: the strong band's
fitted area has a slope of 0.98 to 1.01 against its true area and a mean within 0.4% of
it, and its fitted centre follows the coverage at 17.9 cm⁻¹ per monolayer (true: 18); the
shoulder's mean area is 0.985 to 0.99 times the truth and the weak band's 0.96 to 0.97
times, each scattering about its truth by about the area uncertainty the tool reports. On
the clean-surface frames the absent weak band still takes an area: a median of 7% (run a)
and 18% (run b) of its largest true area, about one reported standard deviation, and up to
one to two times that area in single frames. These are the numbers the data were built to
expose; they are not claims of this repository. The example campaign's notebook 4 states
each of them as a claim checked on execution.

## What the data can and cannot determine

This matters before fitting. CO adsorption is fast enough to stay at equilibrium and the
surface reaction is fast enough that adsorbed oxygen never accumulates, so the outlet CO2
follows the feed almost instantly. The traces therefore determine the CO adsorption
equilibrium constant `K1 = k1/k_1` and the product of the O2 adsorption constant and the
site scale, and little else. A fit that reports six tight constants from this data is
wrong; one that reports two well-determined combinations is right.

## Use

```bash
pip install "git+https://github.com/TransientCatalysis/tcat-data-standard.git"
tcat-validate all .
```

### Regenerating

`scripts/make_synthetic.py` is the only writer of `canonical/`, `calibrations/`,
`manifests/`, `samples/` and `truth/`. It needs the kinetics library and `tcat-spectra`
with its `fit` extra, installed from the lines of the example campaign's `toolchain.txt`
(not `tcat-fit`):

```bash
python scripts/make_synthetic.py            # rewrite every generated file
python scripts/make_synthetic.py --check    # write nothing; fail if anything would change
```

**Every float is written at 12 significant digits**, and every quantity is rounded to that
precision before anything is computed from it: the feed before it is integrated, the
outlet CO2 and the coverages before the counts and the spectra are drawn from them. So the
files do not depend on the last bits of one machine's arithmetic. `--check` compares text
exactly and numbers to one unit in the twelfth significant digit, and it also fails when a
generated directory holds a file the script does not write (a dataset that was renamed, a
calibration whose id changed). `truth.json` records the integrations' Newton certificate
as a threshold and a verdict, and the versions of Python, numpy, jax and the tcat libraries
that wrote the committed files (`generator_environment`); `--check` reports a different
environment and does not fail on it. CI runs `--check` on every push.

## License and citation

Copyright (c) 2026 A. J. Medford and the TransientCatalysis collaboration

The data in this repository is licensed under the Creative Commons Attribution 4.0
International license (SPDX `CC-BY-4.0`). `LICENSE` holds the full legal code; the
human-readable deed is at https://creativecommons.org/licenses/by/4.0/. Cite this
repository through `CITATION.cff`, and the paper above for the model.

**Why this default.** The project DMSP sets CC-BY-4.0 as the default for public datasets,
with CC0-1.0 where unrestricted reuse is preferred and permitted. Every dataset also carries
its own `license` field, which is what actually governs it -- `LICENSE` is the
repository-level default.

**On release.** Data is released no later than publication of the paper it supports. Until
then a dataset's `access_status` says so. Every dataset here is synthetic and `public`.

| Role | Who |
|---|---|
| Data steward | A. J. Medford (Georgia Tech) |
