# Held-out evaluation plan for dataset 5 (fixed before any run on it)

Dataset 5: office-workload dataset (Anders, Bhaduri and Arnrich, Zenodo,
doi:10.5281/zenodo.15681263, CC BY 4.0), laboratory sessions only, 9 participants
(participant 05 excluded as a byte-identical copy of participant 01). State mapping in
`src/calm/features_office.py`. No policy has been run on this dataset when this plan is
committed. It will be run once with the configuration below; no result on it will be used
to change CALM.

## Policy under test

CALM-adapt as implemented in `src/calm/policies.py` at this commit: class-conditional ACI
sets with personal recalibration, charge max(max over the set, expected cost), warm-started
ledgers, V = 200, alpha = 0.1, gamma = 0.05, r = 0.01, kappa = 0.5, eta_b = 0.2, and
online-EM uptake learning with discount delta = 0.998. Default CALM (no uptake learning) is
also reported.

## Baselines

- EU-lambda: lambda tuned per participant on its three calibration participants to the
  largest spend not above the budget (as before).
- EU-net: lambda tuned per participant on the same calibration participants to maximise
  net utility.
- EU-adapt: the expected-utility rule with an online price (ledger on its own expected
  cost, started at the tuned lambda, V = 200) and the same online-EM uptake learner.

## Scenarios (20 days, seeds 1-3, common random numbers)

- S0 stationary user.
- S1 gradual receptivity drift: uptake logit of ambient cues falls linearly to -2.5 and of
  interruptions rises linearly to +1.0 by day 20.
- S2 abrupt receptivity change at day 11: ambient -2.0, interruptions +1.0.
- S3 workload shift at day 11: strain propensity multiplied by 2.5.
- S4 reverse drift: ambient +1.5, interruptions -1.0 by day 20.

## Outcomes

Per participant (mean over seeds): value per day, true spend / budget over 20 days and over
the last 5 days, net utility per day, strained interruptions per day. Share of participants
whose last-5-day spend exceeds 1.1 B.

## Hypotheses (two-sided Wilcoxon signed-rank over participants, Holm over the listed tests)

- H1 (budget under drift): in S1 and S2, CALM-adapt's last-5-day spend is lower than that
  of EU-lambda and of EU-net.
- H2 (net utility under drift): in S1 and S2, CALM-adapt's net utility is higher than that
  of EU-lambda and of EU-net.
- H3 (no loss when stationary): in S0, CALM-adapt's net utility is not more than 5% below
  EU-lambda's (reported as the mean difference with its 95% interval).
- Comparisons with EU-adapt and the remaining scenarios are reported descriptively.

Development results that motivated this plan (WESAD, WDD, Stress-Predict, UNIVERSE): H1
held on all four; H2 held on WESAD, WDD and Stress-Predict against both baselines and on
UNIVERSE against both baselines, while EU-adapt had higher net utility than CALM-adapt on
UNIVERSE.
