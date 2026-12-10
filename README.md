# CALM: Conformal Attention-Ledger Mediation

Simulation code for CALM, an interruption policy for an always-on wearable assistant.
At each 30 s step the assistant chooses to stay silent, interrupt the user with a
foreground item (INT), or show an ambient cue (AMB). The user's latent state
(calm / engaged / strained) is inferred from wrist sensors (Empatica E4 data from the
WESAD dataset) by a classifier whose outputs are turned into conformal sets. CALM
keeps the long-run attention cost under a budget with a Lyapunov-style ledger,
keeps delivered value near a target fraction of arriving value with a help ledger,
adapts its conformal levels online (class-conditional ACI), and recalibrates the
classifier per user from the same sparse self-reports. Learning per-user uptake from
observed responses is optional (`CALM-adapt`) and is meant for users whose receptivity
changes over time.

Everything is a semi-synthetic replay: the sensor windows and true states come from
four public Empatica E4 datasets (WESAD, WDD, Stress-Predict and UNIVERSE), while item arrivals, uptake, costs, and habituation come from the user model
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

## Dataset 3: Stress-Predict (development)

The third dataset is the *Stress-Predict Dataset* (Iqbal et al., Sensors 22:8135, 2022,
doi:10.3390/s22218135; MIT licence). It was first added as a held-out dataset for
version 1 of CALM. Because its results prompted two revisions (see "Versions" below),
it is now treated as a development dataset. Clone https://github.com/italha-d/Stress-Predict-Dataset to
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
```

## Dataset 4: UNIVERSE (held-out validation)

The fourth dataset is *UNIVERSE* (Anders, Moontaha, Real and Arnrich, Scientific Data
11:1000, 2024, doi:10.1038/s41597-024-03738-7; data on Zenodo,
doi:10.5281/zenodo.10371068; CC BY 4.0). Only the controlled laboratory sessions are used:
the relaxation video and the eyes-closed baseline are `calm`, the easy levels of mental
arithmetic, Sudoku, N-back and Stroop are `engaged`, and their hard levels are `strained`.
The mapping and the configuration of CALM (version 3, commit `dcd0f9f`) were committed
before any feature was extracted from this dataset, and it was run once. No UNIVERSE
result has been used to change CALM.

Extract `UN_1xx/LabK/Labeled/<task>/e4_*.pickle` from the Zenodo archives into a
directory of its own. The pickles are read with a restricted unpickler
(`calm.safe_pickle.load_series`) that refuses every global outside a short allow-list.
24 participants and 14,836 windows remain (one segment without a BVP file is skipped,
and segments are split at gaps in the wireless stream).

```
python -m calm.features_universe --root DIR --out data/processed/universe_wrist_features.csv
python experiments/run_main.py --features data/processed/universe_wrist_features.csv --results results/universe
python experiments/run_sweeps.py --features data/processed/universe_wrist_features.csv --results results/universe
python experiments/make_tables.py --dataset universe
python experiments/make_figures.py --dataset universe
python experiments/make_figures.py                  # Pareto and rate figures (all four datasets)
```

## Versions

- Version 1 (commit `8442b77`): worst-case charge over the conformal set, ratio-estimator
  uptake learning, V = 50. Fixed on WESAD and WDD; on Stress-Predict it kept the budget
  but its net utility was 6% below the tuned EU-lambda baseline (Holm p = 0.048).
  Results kept in `results/v1/spd`.
- Version 2 (commit `2211833`): adds per-user recalibration of the classifier and
  posterior (online EM) attribution of uptake; developed on WESAD and WDD. On
  Stress-Predict its net utility was 5% below EU-lambda (Holm p = 0.089).
- Version 3 (commit `dcd0f9f`, current): the charge is the larger of the worst case over
  the set and the expected cost; uptake learning is off by default (`CALM-adapt` turns it
  on); V = 200, chosen from {50, 100, 200, 400} on WESAD, WDD and Stress-Predict.
  Held-out result on UNIVERSE: spend 0.99 of the budget, net utility 77.0 against 78.6
  for EU-lambda (Holm p = 0.14), and coverage of the engaged and strained states below
  the 0.9 target (0.87 and 0.84).

`run_sweeps.py --families` selects the sweep families to run (default: all). 

## Layout

```
src/calm/
  safe_pickle.py   restricted loaders for WESAD and UNIVERSE pickles
  features.py      60 s / 15 s windows, 17 per-window features, per-subject z-scoring
  features_wdd.py  dataset 2 segments, windows and features (same feature code)
  features_spd.py  dataset 3 segments, windows and features (same feature code)
  features_universe.py  dataset 4 segments, windows and features (same feature code)
  classifier.py    leave-one-subject-out HistGradientBoosting classifier, ECE, metrics
  conformal.py     split conformal sets (LAC score) and adaptive conformal inference
  env.py           day generator (semi-Markov replay), items, ground-truth user model
  policies.py      CALM, its ablations, and the baselines (common act/update interface)
  simulate.py      runs a policy on a subject for D days and returns per-day metrics
  tune.py          EU-lambda tuning on calibration subjects
  runner.py        job builders and per-subject workers for the experiments
experiments/       run_main.py, run_sweeps.py, make_figures.py, make_tables.py
tests/test_basic.py, tests/test_features_wdd.py
data/processed/    wesad_, wdd_, spd_ and universe_wrist_features.csv (committed)
results/           CSV outputs of all experiments (committed); results/wdd/, results/spd/ and results/universe/ for datasets 2 to 4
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
