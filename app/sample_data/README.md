# Sample data

A small demonstration subset of nano-computed-tomography slices of a battery
electrode, with hand-drawn reference masks.

```
sample_data/
├── charge_4.5V/        after first charge to 4.5 V
│   ├── images/         16-bit PNG source slices
│   └── masks/          8-bit PNG binary reference masks
└── discharge_1.6V/     after first discharge to 1.6 V
    ├── images/
    └── masks/
```

**20 image/mask pairs**, 10 per charge state. Each mask shares the file name of
the image it annotates. Slices are sampled every 50th through each stack
(`slice_0001` … `slice_0451`) so the subset spans the depth range rather than
clustering at one end.

Images are 512 × 488 px, 16-bit greyscale, occupying roughly 13 000–29 700 of
the available 65 535 — which is why the intensity conversion the app applies is
made explicit rather than implicit. Masks are binary: non-zero is particle.

## Scope and limits

This is a **demonstration subset**, sized for a public repository. It exists so
that a new user can run the app, and so `scripts/validate.py` can confirm the
pipeline works on a given machine.

It is **not** an evaluation set:

- The model-performance figures in [`../README.md`](../README.md) were measured
  on the validation (244), AFC (50) and AFD (50) sets, which are in the
  repository's top-level [`data/`](../../data/) folder. This subset is taken
  from the AFC and AFD test sets.
- The sensitivity analysis in
  [`../docs/preprocessing_validation.md`](../docs/preprocessing_validation.md)
  was measured on the full 100-slice AFC + AFD set, of which this is a fifth.
  Scores computed from these 20 pairs will not reproduce those figures.

Do not report numbers derived from this subset as validation results.

## Licence

[CC BY 4.0](../../LICENSE-DATA), like the full dataset in
[`data/`](../../data/) that these slices come from. This differs from the app's
code, which is under the PolyForm Noncommercial License 1.0.0
([`../LICENSE`](../LICENSE)).
