# CALM: Conformal Attention-Ledger Mediation

Simulation code for CALM, an interruption policy for an always-on wearable assistant.
At each 30 s step the assistant chooses to stay silent, interrupt the user with a
foreground item (INT), or show an ambient cue (AMB). The user's latent state
(calm / engaged / strained) is inferred from wrist sensors (Empatica E4 data from the
WESAD dataset) by a classifier whose outputs are turned into conformal sets. CALM
keeps the long-run attention cost under a budget with a Lyapunov-style ledger,
keeps delivered value near a target fraction of arriving value with a help ledger,
adapts its conformal level online (ACI), and learns per-user uptake from observed
responses.

Everything is a semi-synthetic replay: the sensor windows and true states come from
WESAD, while item arrivals, uptake, costs, and habituation come from the user model
in the specification (`docs/algorithm_spec.md`).

## Reproducing the results

1. Install the dependencies (Python 3.13 was used):

   ```bash
   pip install -r requirements.txt
   pip install -e .        # or run with PYTHONPATH=src
   ```

2. Download WESAD (Schmidt et al., ICMI 2018) from the dataset's official page
   (https://ubicomp.eti.uni-siegen.de/home/datasets/icmi18/) and extract it so that
   each subject is at `DIR/S<id>/S<id>.pkl`, for example `data/raw/WESAD/S2/S2.pkl`.
   Raw data is not part of this repository.

3. Extract the wrist windows and features (about one minute):

   ```bash
   python -m calm.features --wesad data/raw/WESAD --out data/processed/wesad_wrist_features.csv
   ```

   The pickles are read with a restricted unpickler (`src/calm/safe_pickle.py`), which
   refuses every global except the numpy array-reconstruction functions.

4. Run the experiments (multiprocessing with 4 workers):

   ```bash
   python experiments/run_main.py      # E1: main comparison, classifier LOSO
   python experiments/run_sweeps.py    # E2 Pareto sweeps, E3 robustness, E4 receptivity drift
   python experiments/make_figures.py  # manuscript/figures/*.pdf
   python experiments/make_tables.py   # manuscript/tables/*.tex
   ```

5. Run the tests:

   ```bash
   pytest
   ```

## Layout

```
src/calm/
  safe_pickle.py   restricted loader for WESAD pickles
  features.py      60 s / 15 s windows, 17 per-window features, per-subject z-scoring
  classifier.py    leave-one-subject-out HistGradientBoosting classifier, ECE, metrics
  conformal.py     split conformal sets (LAC score) and adaptive conformal inference
  env.py           day generator (semi-Markov replay), items, ground-truth user model
  policies.py      CALM, its ablations, and the baselines (common act/update interface)
  simulate.py      runs a policy on a subject for D days and returns per-day metrics
  tune.py          EU-lambda tuning on calibration subjects
  runner.py        job builders and per-subject workers for the experiments
experiments/       run_main.py, run_sweeps.py, make_figures.py, make_tables.py
tests/test_basic.py
data/processed/    wesad_wrist_features.csv (committed)
results/           CSV outputs of all experiments (committed)
manuscript/        figures/ and tables/ generated from results/
docs/algorithm_spec.md   the specification the code follows
```

## Notes on reproducibility

Every random quantity is drawn from a `numpy` generator seeded from a `SeedSequence`
keyed by (seed, subject, day) or (seed, subject). Arrival streams, state trajectories
and uniform draws for uptake and self-reports are therefore identical across policies
(common random numbers). The classifier and all policies are deterministic given the
features.

## Manuscript

`manuscript/main.tex` uses the Springer Nature LaTeX template (`sn-jnl.cls`,
`sn-mathphys-num.bst`) and targets the *Journal of Ambient Intelligence and Humanized
Computing* collection "The Calm and Invisible Cortex". Build with:

```bash
cd manuscript && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Every entry in `manuscript/references.bib` has a DOI. Each DOI was resolved against
the DOI registry (Crossref/DataCite), and the bibliographic fields were taken from the
registry record. The resolved titles are listed in `docs/reference_verification.csv`.
