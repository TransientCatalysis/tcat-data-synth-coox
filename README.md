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
| `manifests/synth-coox-<T>k-<a\|b>.json` | Six dataset records: 440, 450 and 460 K, two PRBS runs each |
| `canonical/*.csv` | The traces: CO and O2 feed (exact) and outlet CO2 (with noise), in mole fractions |
| `manifests/synth-coox-<T>k-<a\|b>-ms-raw.json` | Six more dataset records, `layer: raw`: the same runs as a mass spectrometer would count them |
| `raw/ms/*.csv` | Count rates of five masses (He, CO, O2, Ar, CO2) in counts/s, with counting noise |
| `calibrations/cal-synth-ms1-*.json` | The sensitivity and cracking records that turn those counts back into mole fractions |
| `samples/SYNTH-LH3.json` | The model catalyst the runs share |
| `truth/truth.json` | The energies, the constants at each temperature, the scale and the noise that produced the data, and the invented instrument |
| `truth/trajectories/*.csv` | Per run, the noise-free outlet CO2 fraction and the coverages of CO* and O* |
| `truth/model-spec-co-ox-3step-lh.json` | The mechanism as a `model-spec` |
| `scripts/make_synthetic.py` | The generator. `--check` fails if a committed file would change |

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
  per site and the outlet CO2 fraction to 10^−3.57.
- Gaussian noise of 5e-6 mole fraction on CO2 only. Peak signal-to-noise is 27 at 440 K,
  61 at 450 K and 129 at 460 K.
- Peak CO conversion is 1.4%, 3.0% and 6.5%. The generator refuses any run above 10%,
  because the reactor model does not deplete the gas.

## The raw mass-spectrometer layer

Each run is also written as the count rates a five-mass quadrupole would report, so that
`tcat-calibrate-ms` has something to calibrate and its output can be checked. The exact
simulated fractions (feed CO and O2, outlet CO2, helium the balance) are pushed forward
through the sensor model `ms-relative-closure` and Poisson counts are drawn.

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
| Dwell per mass | 10 ms (five masses in one 50 ms scan) | `truth.json` and each raw channel's noise model |

- The gain is far higher than a pulse-counting detector sustains. It was set so that the
  counting noise on CO2 is close to the Gaussian noise of the mole-fraction layer.
- The gain drift is there to show what an internal standard is for: it cancels.
- No argon is fed. The sensor model sums over an argon channel, so one is carried and
  reads zero.
- All five masses of a scan carry the same time stamp. A real quadrupole visits them in
  turn; that stagger is not simulated.
- The spectrometer sees what the mole-fraction layer records: the feed CO and O2 and the
  outlet CO2. The reactor model does not deplete the gas.

The mole-fraction files under `canonical/` are **not** the calibration of this layer. Both
come from one integration, with noise drawn separately: Gaussian on CO2 there, Poisson on
every mass here.

Calibrating the counts with the two records recovers the exact fractions to the counting
noise: the rms error of CO2 is 5e-6 to 1e-5 mole fraction over the six runs, 0.99 to 1.01
times what Poisson statistics predict. One systematic is exact and known: the closure
sums the raw m/z 44 rate, so every fraction is low by a factor of at most 1 + 2e-5. The
worked check is notebook 3 of the campaign.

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

Regenerating needs the kinetics library and `tcat-fit` (see the campaign's `toolchain.txt`).
The script is the only writer of the data files, the records and `truth/`:

```bash
python scripts/make_synthetic.py --check
```

## Licence and citation

CC-BY-4.0. Cite this repository through `CITATION.cff`, and the paper above for the model.

| Role | Who |
|---|---|
| Data steward | A. J. Medford (Georgia Tech) |
