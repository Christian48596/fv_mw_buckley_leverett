# FV/MW Buckley–Leverett production solver

This repository contains a production-oriented Python script for one-dimensional Buckley–Leverett transport with:

- a **conservative finite-volume (FV)** transport backbone,
- a **bounded-interval multiwavelet (MW)** reconstruction of the accepted state,
- **Berea values built directly into the parser defaults**,
- a command-line interface for overriding parameters and running other rock/core cases.

This version generates:

- **Figure 1:** `S_w` versus time at a fixed probe location from the FV/MW solver only
- **Figure 2:** `S_w` versus `x` at selected PVI values from the MW-reconstructed FV/MW solver only

No external reference curve is plotted.

## Files

- `fv_mw_buckley_leverett.py`
- `requirements.txt`
- `README.md`
- `LICENSE`

## Installation

```bash
pip install -r requirements.txt
```

## Default behavior

If you run the script without overriding physical parameters, it automatically uses the Berea benchmark values built into the parser.

```bash
python fv_mw_buckley_leverett.py
```

A typical run is:

```bash
python fv_mw_buckley_leverett.py \
  --flux godunov \
  --nx 512 \
  --outdir OUT_BEREA
```


## Probe selection for Figure 1

The probe used in `S_w` versus time can be selected in three ways:

- `--probe-mode mid`  
  Uses the midpoint of the core, `x = L/2`. This is the default and matches the current Berea workflow.

- `--probe-mode fraction --probe-fraction 0.5`  
  Uses a chosen fraction of the core length. For example, `0.5` means `x = L/2`.

- `--probe-mode shock-at-pvi --probe-pvi 0.35`  
  Estimates the Buckley–Leverett shock position at the specified PVI and places the probe there.

You can still override all automatic modes with an explicit physical location:

```bash
python fv_mw_buckley_leverett.py --probe-x 0.05
```

Examples:

```bash
python fv_mw_buckley_leverett.py --probe-mode mid
python fv_mw_buckley_leverett.py --probe-mode fraction --probe-fraction 0.35
python fv_mw_buckley_leverett.py --probe-mode shock-at-pvi --probe-pvi 0.35
```

## Change parameters directly from the command line

Every physical parameter can be changed directly, for example:

```bash
python fv_mw_buckley_leverett.py \
  --phi 0.18 \
  --Swc 0.12 \
  --Sor 0.25 \
  --mu-w 1.0e-3 \
  --mu-o 6.0e-3 \
  --nw 2.5 \
  --no 2.1 \
  --krw0 0.9 \
  --kro0 1.0 \
  --D 0.0381 \
  --L 0.1524 \
  --q-mL-min 0.8 \
  --flux godunov \
  --nx 512 \
  --outdir OUT_OTHER_ROCK
```

## Use a JSON input file

Example JSON:

```json
{
  "phi": 0.18,
  "Swc": 0.12,
  "Sor": 0.25,
  "mu_w": 0.001,
  "mu_o": 0.006,
  "nw": 2.5,
  "no": 2.1,
  "krw0": 0.9,
  "kro0": 1.0,
  "D": 0.0381,
  "L": 0.1524,
  "q_mL_min": 0.8
}
```

Run with:

```bash
python fv_mw_buckley_leverett.py \
  --stone-json my_rock.json \
  --outdir OUT_JSON_CASE
```

Any explicit command-line value overrides the JSON value.

## Command-line help

```bash
python fv_mw_buckley_leverett.py --help
```

## Numerical method summary

The code solves the one-dimensional Buckley–Leverett equation in conservative form,

    dS/dt + dF(S)/dx = 0

with Corey-type relative permeabilities and a monotone finite-volume update. The time discretization is SSPRK2. The FV state is then interpreted as a piecewise-constant function on the normalized interval `[0,1]`, projected into a bounded-interval multiwavelet basis, and reconstructed back to cell averages.

This means:

- **FV controls the shock-compatible transport**
- **MW provides the bounded-domain hierarchical representation of the accepted state**

## Notes

- Berea remains the default benchmark, encoded directly in the parser defaults.
- A power-of-two `nx` is enforced to keep the FV/MW coupling dyadic and clean.
- Figure 1 contains only the FV/MW probe history.
- Figure 2 contains only the MW-reconstructed profiles, and each legend entry reports both `PVI` and the corresponding physical time `t`.
