# CALM: Conformal Attention-Ledger Mediation

Simulation code for CALM, an interruption policy for an always-on wearable assistant.
At each 30 s step the assistant chooses to stay silent, interrupt the user with a
foreground item (INT), or show an ambient cue (AMB). The user's latent state
(calm / engaged / strained) is inferred from wrist sensors (Empatica E4 data from the
WESAD dataset) by a classifier whose outputs are turned into conformal sets. CALM
keeps the long-run attention cost under a budget with a Lyapunov-style ledger,
keeps delivered value near a target fraction of arriving value with a help ledger,
adapts its conformal levels online (class-conditional ACI), recalibrates the
classifier per user from the same sparse self-reports, and learns each user's uptake
online from observed responses (online EM). The learning is aimed at users whose
receptivity changes over time; `CALM-nolearn` is CALM without it.

Everything is a semi-synthetic replay: the sensor windows and true states come from
five public Empatica E4 datasets (WESAD, WDD, Stress-Predict, UNIVERSE and the office
workload dataset), while item arrivals, uptake, costs, and habituation come from the user model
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

   The algorithm overview (`manuscript/figures/calm_overview.pdf`) is drawn in TikZ:
   `cd manuscript/figures_src && pdflatex calm_overview.tex && cp calm_overview.pdf ../figures/`.

   `run_main.py` tunes two EU lambdas per participant on its three calibration
   participants: the budget-tuned lambda (EU-lambda, and the warm start of EU-adapt) and
   the net-tuned lambda (EU-net). Both are written to `results/eu_lambda.csv`
   (columns `lambda`, `lambda_net`), which `run_sweeps.py` reads. `run_sweeps.py
   --families` selects the sweep families to run (default: all).

## Policies

- `CALM`: the method. Class-conditional conformal sets, the attention and help ledgers,
  personal recalibration, online uptake learning (posterior attribution), burden reports
  after interruptions and a learned correction of the cost table. The price of
  attention in the decision score is `max(Q, V)`, so it never falls below the unit
  exchange rate of the net-utility objective. Escalation: an interruption is credited only
  with the value that the ambient path is not expected to deliver before the item's deadline.
- `CALM-nocost`: CALM without burden reports (fixed nominal cost table), the previous main method.
- `CALM-noesc`: CALM without escalation (price floor only).
- `CALM-nofloor`: CALM with the price `Q` instead of `max(Q, V)`, without escalation, without
  cost learning and with the self-report rate `r = 0.01` (CALM uses `r = 0.0025`, `DEFAULT_R` in `src/calm/env.py`). This is the version fixed
  by the pre-registered held-out plan (`docs/heldout_plan_dataset5.md`).
- `CALM-nolearn`: CALM without uptake learning (the version before learning was added).
- Ablations, all with uptake learning and cost learning, so each differs from `CALM` in one component:
  `CALM-priorattr` (prior instead of posterior attribution), `CALM-static`, `CALM-marg`,
  `CALM-noH`, `CALM-noAMB`, `CALM-maxcharge`, `CALM-expcost`, `CALM-uniformSR`,
  `CALM-coldstart`, `CALM-norecal`, `CALM-oracle` (true state, no query cost).
- Baselines: `Push`, `Batch-K`, `Gate`, `EU-lambda` (budget-tuned lambda), `EU-net`
  (net-tuned lambda), `EU-adapt` (online price and the same uptake learner as CALM),
  `DPP-plugin` (no conformal sets, no learning), `WD-minimax` (minimax rule on a static
  prediction set) and `Quota` (EU-net with a hard daily quota on expected cost).

`make_policy` in `src/calm/policies.py` defines the names; `MAIN_POLICIES` lists the main
comparison.

## Non-stationary suite

`experiments/run_nonstationary.py` runs every participant for 20 days (seeds 1-3, common
random numbers) under six scenarios, for EU-lambda, EU-net, EU-adapt, CALM-nolearn, CALM, WD-minimax, Quota, CALM-nofloor,
CALM-noesc, CALM-expcost, CALM-static and CALM-nocost
(the default `--policies`):

- S0: stationary user.
- S1: gradual receptivity drift (ambient-cue uptake logit to -2.5, interruption logit to
  +1.0 by day 20).
- S2: abrupt receptivity change at day 11 (ambient -2.0, interruption +1.0).
- S3: workload shift at day 11 (strain propensity multiplied by 2.5).
- S4: reverse drift (ambient +1.5, interruption -1.0 by day 20).
- S5: sensor drift. The classifier inputs of the EDA and TEMP features are shifted by 0.5
  per day, with noise, over the full 20 days; the user is unchanged.

`experiments/stats_nonstationary.py --results DIR` then compares CALM with each baseline
(EU-lambda, EU-net, EU-adapt, WD-minimax, Quota, CALM-nolearn, CALM-nofloor, CALM-noesc, CALM-nocost) per scenario: paired two-sided Wilcoxon tests on
the net utility per day and on the last-5-day spend (in units of B), Holm-corrected over
all tests in the file, with the number of participants favouring CALM.

```bash
python experiments/run_nonstationary.py --results results/office      # nonstationary.csv, _summary.csv
python experiments/stats_nonstationary.py --results results/office    # nonstationary_stats.csv
python experiments/make_tables.py --nonstationary                     # manuscript/tables/nonstationary.tex
python experiments/make_figures.py                                    # nonstationary_spend/value.pdf (S1)
```

Simulator sensitivity (development datasets; drift size, cost shape, misspecified cost and
uptake tables; about two hours on four cores, plus about two more for CALM-nocost, the
ablation without burden reports that the summary compares with CALM). The per-day outputs are not committed; the
summaries are, together with `manuscript/tables/sensitivity.tex`:

```bash
python experiments/sensitivity.py --condition drift2.0 --features data/processed/wesad_wrist_features.csv \
    --results results/sensitivity/wesad/drift2.0      # one run per dataset and condition
python experiments/summarize_sensitivity.py           # results/sensitivity/summary.csv, the table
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
doi:10.3390/s22218135; MIT licence). It is a development dataset: its results were used
when CALM was revised. Clone https://github.com/italha-d/Stress-Predict-Dataset to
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

## Dataset 4: UNIVERSE

The fourth dataset is *UNIVERSE* (Anders, Moontaha, Real and Arnrich, Scientific Data
11:1000, 2024, doi:10.1038/s41597-024-03738-7; data on Zenodo,
doi:10.5281/zenodo.10371068; CC BY 4.0). Only the controlled laboratory sessions are used:
the relaxation video and the eyes-closed baseline are `calm`, the easy levels of mental
arithmetic, Sudoku, N-back and Stroop are `engaged`, and their hard levels are `strained`.
The mapping and the configuration of CALM at commit `dcd0f9f` were committed before any
feature was extracted from this dataset, and it was run once. No UNIVERSE result has
been used to change CALM.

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
python experiments/make_figures.py                  # Pareto and rate figures (all datasets with results)
```

## Dataset 5: office workload (held-out)

The fifth dataset is the office-workload dataset of Anders, Bhaduri and Arnrich (Zenodo,
doi:10.5281/zenodo.15681263; CC BY 4.0): Empatica E4 wrist recordings of everyday office
activities with PsychoPy task logs. Download it and extract the `Participant NN/Lab K/`
folders to a directory of your choice. Only the laboratory sessions are used, and 9
participants remain. Participant 05 is excluded because its E4 and PsychoPy files are
byte-identical to those of participant 01, and participant 04 Lab 1 has no E4 files.

* calm = the relaxation video and the eyes-closed routine; engaged = the reading and
  summary tasks (story and paper); strained = the N-back task and the hard Stroop level.
  The practice Stroop level is not used.
* Windows and the 17 features are computed by the same code as the other datasets
  (`src/calm/features_office.py`).

The evaluation is held out: the policy configuration, the baselines and the hypotheses were
fixed in `docs/heldout_plan_dataset5.md` before the single run on this dataset, and no
result on it was used to change CALM. The plan was written when the learning variant was
called `CALM-adapt`; that variant is `CALM` in the current code, and the plan's default CALM
is `CALM-nolearn`. The raw output of the run is `results/office/scenarios_20day.csv`.

```bash
python -m calm.features_office --root DIR --out data/processed/office_wrist_features.csv
python experiments/run_main.py --features data/processed/office_wrist_features.csv --results results/office
python experiments/run_sweeps.py --features data/processed/office_wrist_features.csv --results results/office
python experiments/make_tables.py --dataset office      # manuscript/tables/office_*.tex
python experiments/make_figures.py --dataset office     # manuscript/figures/office_*.pdf
```

## Layout

```
src/calm/
  safe_pickle.py   restricted loaders for WESAD and UNIVERSE pickles
  features.py      60 s / 15 s windows, 17 per-window features, per-subject z-scoring
  features_wdd.py  dataset 2 segments, windows and features (same feature code)
  features_spd.py  dataset 3 segments, windows and features (same feature code)
  features_universe.py  dataset 4 segments, windows and features (same feature code)
  features_office.py  dataset 5 segments, windows and features (same feature code)
  classifier.py    leave-one-subject-out HistGradientBoosting classifier, ECE, metrics
  conformal.py     split conformal sets (LAC score) and adaptive conformal inference
  env.py           day generator (semi-Markov replay), items, ground-truth user model
  policies.py      CALM, its ablations, and the baselines (common act/update interface)
  simulate.py      runs a policy on a subject for D days and returns per-day metrics
  tune.py          EU-lambda (budget) and EU-net (net utility) tuning on calibration subjects
  runner.py        job builders and per-subject workers for the experiments
experiments/       run_main.py, run_sweeps.py, run_nonstationary.py, stats_nonstationary.py,
                   make_figures.py, make_tables.py
tests/test_basic.py, tests/test_features_wdd.py, tests/test_features_office.py
data/processed/    wesad_, wdd_, spd_, universe_ and office_wrist_features.csv (committed)
results/           CSV outputs of all experiments (committed); results/wdd/, results/spd/, results/universe/ and results/office/ for datasets 2 to 5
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
