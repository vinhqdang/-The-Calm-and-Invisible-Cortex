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

## Dataset 2: Wearable Device Dataset (induced stress and structured exercise)

The second dataset is the *Wearable Device Dataset from Induced Stress and Structured
Exercise Sessions* (PhysioNet, version 1.0.1, Empatica E4 wrist recordings, ODC-By).
Download it from https://physionet.org/content/wearable-device-dataset/1.0.1/ and
extract the archive so that the folder `Wearable_Dataset/` with its `STRESS/` and
`AEROBIC/` sub-folders is available, for example at
`data/raw/WDD/Wearable_Dataset`. Raw data is not part of this repository.

The pipeline is the same as for WESAD, with these differences:

* The 28 participants (16 from the first recording batch `S..`, 12 from the second
  batch `f..`) are listed in `src/calm/features_wdd.py`. S02, S12, f07, f14 and
  f15-f18 are excluded as described there.
* States: calm = baseline and rest segments, engaged = stationary cycling (AEROBIC
  session, from the first to the last button press), strained = TMCT and the speech
  or arithmetic blocks. The segments are defined by button-press index in
  `features_wdd.py`; the Stroop block of the first batch and the short speech tasks of
  the second batch are not used.
* Windows and the 17 features are computed by the same code as WESAD
  (`calm.features.window_features`).

Commands (run from the repository root):

```bash
python -m calm.features_wdd --root data/raw/WDD/Wearable_Dataset --out data/processed/wdd_wrist_features.csv
python experiments/run_main.py --features data/processed/wdd_wrist_features.csv --results results/wdd
python experiments/run_sweeps.py --features data/processed/wdd_wrist_features.csv --results results/wdd
python experiments/make_tables.py --dataset wdd     # manuscript/tables/wdd_*.tex, results/wdd/summary_*.csv
python experiments/make_figures.py --dataset wdd    # manuscript/figures/wdd_*.pdf
```

`make_tables.py` also writes `manuscript/tables/state_coverage.tex` (coverage by true
state on all datasets). Every sweep family is run on every dataset.

## Dataset 3: Stress-Predict (held-out validation)

The third dataset is the *Stress-Predict Dataset* (Iqbal et al., Sensors 22:8135, 2022,
doi:10.3390/s22218135; MIT licence). It was added only after the configuration of CALM
had been fixed on WESAD and dataset 2, and it was run once with that configuration
unchanged. Clone https://github.com/italha-d/Stress-Predict-Dataset to
`data/raw/Stress-Predict-Dataset` (raw data is not part of this repository).

- States: baseline and rests are `calm`, the Stroop test is `engaged`, the interview is
  `strained`; hyperventilation is not used. The mapping was fixed before any run.
- Task boundaries come from the authors' per-second labels
  (`Processed_data/Improved_All_Combined_hr_rsp_binary.csv`), because the tag files of
  S06, S17, S18 and S30 are corrupted or offset. S01 is excluded (different file layout,
  absent from the labels), which leaves 34 participants and 5,055 windows.

```
python -m calm.features_spd --root data/raw/Stress-Predict-Dataset --out data/processed/spd_wrist_features.csv
python experiments/run_main.py --features data/processed/spd_wrist_features.csv --results results/spd
python experiments/run_sweeps.py --features data/processed/spd_wrist_features.csv --results results/spd
python experiments/make_tables.py --dataset spd     # manuscript/tables/spd_*.tex
python experiments/make_figures.py --dataset spd    # manuscript/figures/spd_*.pdf
python experiments/make_figures.py                  # Pareto and rate figures (all three datasets)
```

`run_sweeps.py --families` selects the sweep families to run (default: all). 

## Layout

```
src/calm/
  safe_pickle.py   restricted loader for WESAD pickles
  features.py      60 s / 15 s windows, 17 per-window features, per-subject z-scoring
  features_wdd.py  dataset 2 segments, windows and features (same feature code)
  features_spd.py  dataset 3 segments, windows and features (same feature code)
  classifier.py    leave-one-subject-out HistGradientBoosting classifier, ECE, metrics
  conformal.py     split conformal sets (LAC score) and adaptive conformal inference
  env.py           day generator (semi-Markov replay), items, ground-truth user model
  policies.py      CALM, its ablations, and the baselines (common act/update interface)
  simulate.py      runs a policy on a subject for D days and returns per-day metrics
  tune.py          EU-lambda tuning on calibration subjects
  runner.py        job builders and per-subject workers for the experiments
experiments/       run_main.py, run_sweeps.py, make_figures.py, make_tables.py
tests/test_basic.py, tests/test_features_wdd.py
data/processed/    wesad_, wdd_ and spd_wrist_features.csv (committed)
results/           CSV outputs of all experiments (committed); results/wdd/ and results/spd/ for datasets 2 and 3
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
