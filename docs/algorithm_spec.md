# CALM: Conformal Attention-Ledger Mediation — design specification

This document is the authoritative specification for the code in `src/calm/`.

## 1. Problem

An always-on assistant (wearable / ambient) receives *assistance items* (reminders,
suggestions, alerts). At each decision step (30 s) it chooses one action:

* `NONE`  — stay silent (defer everything),
* `INT(i)` — foreground interruption delivering item *i* (haptic + audio),
* `AMB(i)` — ambient / peripheral cue for item *i* (glanceable display).

The user's latent state `s_t ∈ {0: calm, 1: engaged, 2: strained}` is not observed;
a wrist-sensor classifier gives probabilities `pi_t`. Interrupting in the wrong state
is costly. The assistant must (a) keep its long-run attention cost below a budget
`B` per step (calm), (b) deliver a target fraction `rho` of the assistance value that
arrives (helpful), and (c) adapt to the individual user.

## 2. Data and simulator (semi-synthetic replay of WESAD wrist data)

* WESAD wrist (Empatica E4): ACC 32 Hz (3 axes), BVP 64 Hz, EDA 4 Hz, TEMP 4 Hz.
  Labels at 700 Hz: 1 baseline, 2 stress, 3 amusement, 4 meditation (others ignored).
* State map: baseline, meditation -> 0 calm; amusement -> 1 engaged; stress -> 2 strained.
* Windows: 60 s length, 15 s hop, inside contiguous label segments; a window is kept
  only if >= 95 % of its 700 Hz labels equal one condition.
* Features per window (17): EDA mean, std, slope, range, number of SCR peaks
  (find_peaks on 1 Hz-lowpassed EDA, prominence 0.02); TEMP mean, std, slope;
  HR mean, IBI SDNN, IBI RMSSD (BVP peaks, distance >= 0.33 s); ACC magnitude mean, std,
  and per-axis means (x,y,z) ; ACC magnitude 95th percentile.
  Per-subject z-scoring of every feature (unsupervised, uses only that subject's windows).
* Day generator: T = 960 steps (8 h at 30 s). States follow a semi-Markov chain;
  dwell in steps ~ Uniform{6..40}; transitions
  P = [[0,0.5,0.5],[0.6,0,0.4],[0.7,0.3,0]].  Initial state 0.
  For each episode of state s, the feature stream is a contiguous run of that subject's
  windows of state s starting at a random offset, advancing 2 windows (30 s) per step,
  wrapping around the pool (pool = windows of state s concatenated in time order).
* Optional sensor drift (robustness experiment): on day k (0-based) of D days, features
  get additive offset `k*delta` on EDA/TEMP features and Gaussian noise `sigma_k`.

## 3. Assistance items

Per step an item arrives with probability `lam_day`, drawn per (seed, subject, day) from
Uniform(0.02, 0.10) (2.4-12 items per hour). A strain propensity `kappa_day ~ Uniform(0.5, 1.5)`
multiplies the transition probabilities into state 2 (rows renormalised). Class with
probs (0.5, 0.35, 0.15): low (v=1, deadline 120 steps), medium (v=3, 40), high (v=8, 20).
Value when delivered after age d: `v*exp(-d/deadline)`; item expires (lost) when
`d >= deadline`.

## 4. Ground-truth user model (used only by the simulator for outcomes)

* Nominal cost `c0(a,s)`: INT = [1.0, 2.0, 6.0], AMB = [0.1, 0.2, 0.5].
* Nominal uptake `p0(a,s)`: INT = [0.95, 0.85, 0.55], AMB = [0.6, 0.35, 0.08].
* Habituation load `F`: `F_{t+1} = exp(-1/40) F_t + 1[INT at t]`.
* True per-user heterogeneity (drawn once per subject per seed): cost multiplier
  `m_c ~ LogNormal(0, 0.25)`, uptake logit shift `z ~ Normal(0, 0.5)`.
* True cost of action a at step t: `m_c*c0(a,s_t)*(1 + 0.1*F_t if a==INT else 1)`.
* True uptake prob: `sigmoid(logit(p0(a,s_t)) + z) * (exp(-0.15*F_t) if a==INT else 1)`.
* If uptake: item delivered, value realized, removed from queue. Otherwise it stays.
* Self-report (EMA) for calibration: each step, with probability `r_t` (CALM: `r = 0.0025` if
  `|Gamma_t| > 1`, `kappa*r = 0.00125` otherwise) a
  policy that *uses labels* asks the user for their state; costs `c_q = 0.3`
  (charged to that policy's true cost), returns true `s_t`.

## 5. CALM algorithm (proposed)

State kept: per-state calibration scores `S_cal^s`, per-state ACI levels `alpha^s_t`, ledgers `Q_t`, `H_t`,
uptake counts `(A_{a,s}, N_{a,s})`, habituation estimate `F_t` (the assistant knows
its own interruption history).

At each step t:

1. `pi_t = f(x_t)`, personally recalibrated: `pi_t(s) <- pi_t(s) exp(b_s) / sum_k pi_t(k) exp(b_k)`
   (step 7 fits the offsets b). Class-conditional (Mondrian) conformal set (LAC score `1 - pi(s)`):
   `q^s_t = Quantile_{ceil((n_s+1)(1-alpha^s_t))/n_s}(S_cal^s)` (+inf if alpha^s_t <= 0 or n_s = 0);
   `Gamma_t = {s : 1 - pi_t(s) <= q^s_t}`, always add argmax.
   `pt_t(s) = pi_t(s) / sum_{Gamma_t} pi_t` for s in Gamma_t, else 0.
2. Robust-expected charge: `chat(a) = max(max_{s in Gamma_t} c0(a,s), E_{pi_t}[c0(a,.)]) * hab(a)`
   (never below the robust charge, so every guarantee of the robust charge holds; the
   expected term guards the steps on which the set misses the true state), with
   `hab(INT) = 1 + 0.1 F_t`, `hab(AMB) = 1`.
3. Expected uptake (learned online by default; nominal `p0` in the CALM-nolearn variant): `phat(a,s) = a_{a,s}/(a_{a,s}+b_{a,s})`, times
   `exp(-0.15 F_t)` for INT. Benefit `uhat_i(a) = v_i(d_i) * sum_s pt_t(s) phat(a,s)`.
4. Score `J(i,a) = (V + H_t) * uhat_i(a) - max(Q_t, V) * chat(a)` (price floor: the price of
   attention never falls below the unit exchange rate of net utility; `CALM-nofloor` uses `Q_t`). Choose argmax over pending
   items and a in {INT, AMB}; if max J <= 0 or no items: NONE.
   Escalation (CALM and its ablations; off in `CALM-noesc` and `CALM-nofloor`): an
   interruption is credited only with the value that the ambient path would not deliver
   before the item's deadline. With `W = V + H_t`, `kappa = max(Q_t, V)/W`,
   `p = sum_s pt_t(s) phat(AMB,s)`, `rho = 1 - p`, remaining steps `K_i = max(dl_i - age_i, 1)`,
   decay `d_i = exp(-1/dl_i)`, `g = rho d_i`:
   `C_i = max(v_i(d_i) p (1 - g^K)/(1 - g) - kappa chat(AMB) (1 - rho^K)/(1 - rho), 0)`
   (expected discounted value of offering the item by ambient cue at every remaining step,
   net of the charged ambient cost), and
   `J(i,INT) = W * u_int * max(v_i(d_i) - C_i, 0) - max(Q_t, V) * chat(INT)` with
   `u_int = sum_s pt_t(s) phat(INT,s) exp(-0.15 F_t)`. `J(i,AMB)` is unchanged. Since
   `J(i,INT)` can only decrease, every guarantee holds unchanged.
5. (All CALM variants except CALM-nolearn) Observe uptake y (if acted). Update a discounted ratio estimator for the chosen
   action with soft attribution, removing the known habituation factor
   `h = exp(-0.15 F_t)` for INT (h = 1 for AMB): discount `A_{a,.} <- delta*A_{a,.}`,
   `N_{a,.} <- delta*N_{a,.}` (delta = 0.998), then with posterior attribution (online EM)
   `w(s) ∝ pt(s) * (phat(a,s)*h if y else 1 - phat(a,s)*h)`, normalised over s:
   `A_{a,s} += w(s)*y`, `N_{a,s} += w(s)*h`; `phat = clip(A/N, 0.01, 0.99)`.
   Since E[y | s] = p_s*h, A/N estimates the base uptake p_s. Attributing by pt alone
   (`w = pt`, the ratio estimator of the first version) smears the per-state estimates
   towards each other: uptake in calm is underestimated and INT uptake in strained
   overestimated, which raises strained interruptions.
   Priors: `A = 5*p0`, `N = 5`.
6. Ledgers: `Q_{t+1} = max(Q_t + chat(a_t) + c_q*1[queried] - B, 0)`
   (chat(NONE)=0); `H_{t+1} = min(max(H_t + rho*A_t - R_t, 0), H_max)`, where
   `A_t` = sum of base values of items arriving at t, `R_t` = value delivered at t.
7. Self-report requested with prob `r_t = r` if `|Gamma_t| > 1`, else `kappa*r` (targeted).
   If a label s arrived: `err = 1[s not in Gamma_t]`, weight `w = r / r_t`,
   `alpha^s <- alpha^s + gamma*w*(alpha - err)` (only the reported state's level moves).
   Personal recalibration: one IPW-weighted SGD step on the log-loss of the recalibrated
   `pi_t` at the label, `b <- b + eta_b*w*(e_s - pi_t)`, then centre b and clip to [-3, 3].

Defaults: `B = 0.06`, `rho = 0.5`, `V = 200`, `Q_1 = V` (warm start at unit exchange rate),
`H_max = 50`, `alpha = 0.1`, `gamma = 0.05`, `r = 0.0025`, `kappa = 0.5`, `delta = 0.998`, `eta_b = 0.2`. ACI state, ledgers and uptake counts persist across the
D days of the same simulated user (Q/H are reset to 0 at the start of each day? NO:
they persist; F resets each day).

## 6. Baselines and ablations

* `Push`: INT the oldest eligible pending item (immediate notification). Push, Batch-K
  and Gate never re-offer an item within 20 steps of its last offer (cool-down).
* `Batch-K`: only at steps t % K == 0 (K = 60) start a digest: INT highest-value
  pending items on consecutive steps until the queue is empty; otherwise NONE.
* `Gate` (interruptibility classifier): argmax pi = calm and max pi >= 0.5 -> INT the
  highest-value item; argmax = engaged -> AMB highest-value item; strained -> NONE.
* `EU-lambda` (expected-utility, Horvitz-style): for each item/action,
  `E_pi[p0(a,s)] v_i(d_i) - lambda * E_pi[c0(a,s)]*hab(a)`; act on max if > 0.
  lambda tuned on 3 tuning subjects (not the test subject) to match budget B.
* `EU-net`: the same rule with lambda tuned on the same subjects to maximise net utility.
* `EU-adapt`: the EU rule with an online price (ledger on its expected cost, Q_1 = lambda*V
  with the budget-tuned lambda) and the online-EM uptake learner of CALM; no conformal sets,
  no help ledger, no labels.
* `DPP-plugin`: CALM with expected cost `E_pi[c0]*hab` instead of conformal max,
  no help ledger (H = 0), nominal uptake p0 (no learning), no labels.
* `CALM-static`: split conformal with fixed alpha (no ACI updates, no queries).
* Ablations: `CALM-expcost` (CALM with the expected nominal cost `E_pi[c0]*hab` as the
  ledger charge; isolates the conformal charge), `CALM-noH` (H = 0), `CALM-noAMB` (INT only),
  `CALM-oracle` (Gamma_t = {s_t}, pt = one-hot, no query cost) as an upper reference.
* `CALM-marg`: marginal conformal sets with a single ACI level (shows why per-state coverage
  matters). `CALM-uniformSR`: self-reports at rate r on every step. `CALM-coldstart`: Q_1 = 0.
  `CALM-static` uses class-conditional split conformal sets without ACI updates or queries.
  `CALM-maxcharge`: the pure robust charge. `CALM-nolearn`: nominal uptake p0, no learning;
  `CALM-priorattr`: learning with attribution by pt instead of the posterior.
  `CALM-noesc`: CALM without escalation (version 5).
  `CALM-nofloor`: CALM without the price floor and without escalation (price `Q_t/V`),
  the pre-registered version 4.
  `CALM-nocost`: CALM without burden reports (nominal cost table).
  Every ablation keeps uptake learning and cost learning on (except `CALM-nocost` and
  `CALM-nofloor`, see above).
  `CALM-norecal`: no personal recalibration (b = 0).

Revision history. Version 1 (commit 8442b77) had neither personal recalibration nor
posterior attribution. After its single run on the held-out Stress-Predict data, where
it trailed the tuned EU-lambda, both components were developed on WESAD and dataset 2
only, `eta_b` was chosen from {0.05, 0.2, 0.5} on those datasets, and the configuration
was frozen and committed before Stress-Predict was run again (version 2, commit 2211833).
Version 2 beat the tuned EU-lambda on WESAD and dataset 2 but still trailed it on
Stress-Predict (78.1 vs 82.2 net per day). Stress-Predict then became a third development
dataset. Version 3 was chosen on all three development datasets:
the robust-expected charge, V = 200 (from {50, 100, 200, 400}) and nominal uptake by
default, with uptake learning kept as the CALM-adapt variant, because learning lowered
net utility in stationary conditions even with the true state known while raising it
when receptivity drifts. UNIVERSE (dataset 4) was added as the new held-out dataset and
run once with version 3 frozen.
Version 4 (this specification) makes uptake learning (formerly CALM-adapt) the default
and evaluates CALM on users who change: 20-day scenarios S0-S5 (experiments/run_nonstationary.py)
with EU-net and EU-adapt as additional baselines. UNIVERSE is now a development dataset; the
office-workload dataset (dataset 5) is held out under the plan in docs/heldout_plan_dataset5.md.
Version 5 adds the price floor (`max(Q_t, V)` in the score) to CALM and all its ablations,
after the 2026 baselines showed that unfloored CALM spends attention at a price below one
when the user underspends. It was found on WESAD and then run on all five datasets at once;
the decision to adopt it was taken after seeing the results on all five. The version
pre-registered for the office dataset is version 4, now the ablation `CALM-nofloor`; the
confirmatory test is reported for that version, and version 5 results on the office
dataset are exploratory.
Version 6 adds escalation (step 4) to CALM and all its ablations, after the comparison with
Quota showed that version 5 interrupts for items that the ambient channel would deliver
anyway, so that it lost to the net-tuned rules when the user does not change. It was
developed on WESAD and Stress-Predict (seed 1, S0 and S1), checked on all four development
datasets, and then run on all five; office results for version 6 are exploratory. Two
other changes tried at the same time were rejected on the development data: a
self-report rate lowered when the decision does not depend on the state (worse coverage
and net utility on Stress-Predict) and an ambient timing rule that waits for a calm
moment (large loss of delivered value).
Version 7 lowers the self-report rate from `r = 0.01` to `r = 0.0025` (about two reports
per day), after version 6 still trailed the net-tuned rules on Stress-Predict in S0 by about
its report cost. The rate was chosen on the four development datasets (seed 1; S0, S1, S5;
r times 1, 1/2, 1/4, 1/10): 1/4 was at least as good as r = 0.01 in 11 of the 12 cells
(0.2 lower on WDD S0) and kept net utility under sensor drift, which 1/10 did not on WESAD.
The check is reproduced by `experiments/select_report_rate.py` (outputs in
`results/rate_selection/`). Office results for version 7 are exploratory. CALM-nofloor keeps
the pre-registered rate `r = 0.01`. No other component changed.

Version 8 adds burden reports after interruptions to CALM and to all its ablations except
`CALM-nofloor`. After an interruption the user rates its disruption; a report is requested
with rate r_beta = 0.5 and the rating has noise sd 0.3. The cost table is corrected by a
Bayesian linear model with prior sd 0.5 on the intercept and on the load slope, with load
scores 0, 0.5 and 1. The INT row of the table gets intercept and slope, and the AMB row gets
the intercept only. Each learned log correction is clipped to [-3, 3] (`COST_CLIP`), and the
query gate of policies with cost learning is Q* = (V + H_max) v_max / (c_min e^-3), so that
Lemma 1 and the theorems hold with the learned table in use. These burden reports and the learned correction of the cost table are
part of CALM. `CALM-nocost` is the previous CALM (version 7, nominal cost table), and
`CALM-nofloor` is unchanged (no floor, no escalation, no cost learning, r = 0.01).
  DPP-plugin uses the same V and warm start as CALM.

## 7. Classifier

Leave-one-subject-out. For test subject j: 3 other subjects (fixed rotation) form the
calibration set, remaining 11 train a `HistGradientBoostingClassifier(max_iter=200,
learning_rate=0.05, max_leaf_nodes=15, class_weight='balanced')`. Also report LOSO
accuracy / macro-F1 / ECE of the classifier on the test subject's windows.

## 8. Metrics (per simulated user-day)

delivered value; true attention cost (incl. query cost); net utility = value - cost;
interruptions during strained state; budget compliance (cost <= B*T);
help ratio = delivered value / arrived base value; on-time delivery of high items;
empirical coverage of Gamma (all steps); mean |Gamma|; mean delivery latency.

## 9. Additional experiment

E4 receptivity drift: D = 10 days; true AMB uptake logit decreases by 0.25 per day and
INT uptake logit increases by 0.1 per day; policies CALM, CALM-nolearn, CALM-priorattr, CALM-marg, EU-lambda, EU-net, EU-adapt, DPP-plugin.

E5 non-stationary users (main evaluation): 20 days, seeds 1-3, scenarios S0 stationary,
S1 gradual receptivity drift (AMB logit -> -2.5, INT logit -> +1.0 by day 20), S2 abrupt change
at day index 10 (AMB -2.0, INT +1.0), S3 strain propensity x2.5 from day index 10, S4 reverse
drift (AMB +1.5, INT -1.0), S5 sensor drift (build_inputs with delta = 0.5 over 20 days);
policies EU-lambda, EU-net, EU-adapt, CALM-nolearn, CALM.
