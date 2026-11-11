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
| `samples/SYNTH-LH3.json` | The model catalyst the runs share |
| `truth/truth.json` | The energies, the constants at each temperature, the scale and the noise that produced the data |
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

Regenerating needs the kinetics library and `tcat-fit` (see the campaign's `toolchain.txt`):

```bash
python scripts/make_synthetic.py --check
```

## Licence and citation

CC-BY-4.0. Cite this repository through `CITATION.cff`, and the paper above for the model.

| Role | Who |
|---|---|
| Data steward | A. J. Medford (Georgia Tech) |
