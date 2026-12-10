# Noise-adaptive penalty weighting for low-dose CT

Code for the paper "Noise-adaptive penalty weighting for edge-preserving diffusion in low-dose computed tomography reconstruction: analysis, numerical verification, and a controlled simulation study" (Y. Zhang, B. Pang), submitted to *Medical & Biological Engineering & Computing*.

Table and figure numbers below refer to the submitted manuscript. "Tables S1–S3" are in Online Resource 1.

## Files

| File | Contents |
|---|---|
| `ctsim.py` | phantoms, analytic projections, projectors, noise model, FBP, FBP noise map |
| `recon.py` | PWLS solver (SQS with Nesterov momentum), penalties, Perona-Malik |
| `prepare.py` | builds the projectors, ground truth and sinograms in `data/` |
| `exp_noise.py` | noise formula vs. Monte Carlo (Table 5, Fig. 2) |
| `exp_consistency.py` | consistency order of the discrete operator (Fig. 3d) |
| `exp_main.py` | main comparison of nine methods (Tables 7, 8 and S1–S3, Fig. 4) |
| `exp_extra.py` | convergence, stability, noise-resolution, design and hybrid studies (Table 6, Figs. 3 and 5, Table 9) |
| `prepare_real.py` | reads the LoDoPaB-CT ground-truth slices and builds the real-anatomy test data |
| `exp_real.py` | real-anatomy test on LoDoPaB-CT chest slices |
| `make_real.py` | Table 10, paired tests and Fig. 6 from the real-anatomy results |
| `make_tables.py`, `make_figures.py` | tables and figures from `results/` |
| `results/` | raw results used in the paper |

## Data for the real-anatomy test

Download `ground_truth_train_000.hdf5` from the LoDoPaB-CT dataset (Leuschner et al., Sci Data 2021; https://zenodo.org/records/3384092) and place it in `data/`. The file is not included here because of its size. LoDoPaB-CT is derived from LIDC-IDRI (Armato et al., Med Phys 2011).

## Run

Python 3.13 was used.

```
pip install -r requirements.txt
python prepare.py
python exp_noise.py
python exp_consistency.py
python exp_main.py            # or split over workers: python exp_main.py 0 2 and python exp_main.py 1 2
python exp_extra.py conv
python exp_extra.py euler
python exp_extra.py nr
python exp_extra.py design
python exp_extra.py hybrid
python prepare_real.py
python exp_real.py 10000
python exp_real.py 5000
python make_tables.py
python make_figures.py
python make_real.py
```

`exp_main.py` skips cases that already have a result file in `results/`, so delete those files to run it again. All random seeds are fixed. On a 2-core machine the main study takes about 3 hours.

## Licence

MIT
