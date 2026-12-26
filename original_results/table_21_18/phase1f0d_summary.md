# Phase 1F.0D — Offline Replay Diagnostics

**Phase 1F.0 gate: FAIL (unchanged).** Dataset: `sha256:87575ddfbfb3eee3487d9cbec7a61bc0bb36866259faa88abc18c3394cd5217a`.

This run is diagnostic only. It made zero solver calls, ran zero HPO trials, and performed zero Custom NEAT retraining.

## Main comparison

| Evidence | Custom NEAT | Disjoint ridge | Interpretation |
| --- | --- | --- | --- |
| Trajectory-balanced MSE | 0.056941 | 0.036806 | Predictive evidence favors ridge |
| Positive-reward MAE | 0.516732 | 0.349340 | Predictive evidence favors ridge |
| IPS | 0.149197 | 0.142338 | Point estimate favors Custom NEAT |
| SNIPS | 0.159624 | 0.133115 | Point estimate favors Custom NEAT |
| Matches / 1,988 | 120 | 135 | Sparse support |
| ESS | 119.1 | 134.1 | Policy-value evidence inconclusive |
| Coverage | 4 | 12 | Custom NEAT is concentrated |

## Scientific diagnosis

1. Custom NEAT loses on positive and saturated outcomes. On former-test positive events its pooled MSE is 0.412110 versus 0.196463; on saturated outcomes it is 0.735435 versus 0.368492. It is better on zero targets (0.005949 versus 0.012283), so zeros offset rather than cause the relative regression. The weak-start MSE gap is 0.038307, compared with 0.001964 for strong starts. Custom NEAT wins MSE on 2 of 10 trajectories; ridge wins on 8.

2. Zero reward dominance is a major formulation difficulty: 87.6% of all targets are zero. It encourages near-zero predictions and leaves only 492 nonzero labels across sixteen partially observed actions. It does not by itself explain why Custom NEAT loses to ridge, because Custom NEAT predicts zero outcomes more accurately.

3. Clipping discards magnitude: 254 observations are clipped, including 245 positive observations spanning 240 distinct reconstructed relative gains (0.0203259 to 0.30708). Materially different improvements are collapsed to +1: **True**.

4. The selected HPO score first appeared at trial 303 of 400, leaving 97 trials without improvement. Its trial validation MSE was 0.047720, but the separately retrained frozen champion scored 0.061319. The final champion improves slightly from validation to former test, while ridge improves more; Custom NEAT's disadvantage widens from 31.0% to 54.7%. Reusing two seed-5 trajectories for 400 selections plus this retraining gap is consistent with validation-selection instability and possible over-selection, not proof of validation overfitting.

5. Custom NEAT selects only 4 actions: multi_nurse_cycle:alns_cycle, weekend_block_swap:alns_weekend, local_branching:alns_lb_milp_k4, local_branching:alns_lb_milp_k8. Its top action share is 48.4% and top-four share is 100.0%. The two local-branching actions have the strongest observed positive rates, but weekend block swap receives 734 selections despite no positive logged rewards in the full dataset. Strong and weak starts use the same three dominant actions, with the fourth appearing only eight times. This is suspicious extrapolation from weakly constrained outputs, although coverage alone is not proof of collapse.

6. Custom NEAT's IPS/SNIPS point estimates are higher, but only 120 matches (6.04%) contribute. The trajectory-cluster bootstrap intervals in the JSON and OPE tables quantify instability. A positive point estimate with weak effective support does not establish online superiority.

7. A fixed, train-only exploratory two-stage model reaches positive/nonpositive AUC 0.910 on validation and 0.930 on former-test diagnostic data; its MSE is 0.048524 and 0.035275, respectively. This supports redesigning the target/loss around improvement probability times conditional magnitude, but it is diagnostic evidence and cannot replace the frozen baselines. Freeze that redesign and its validation protocol before generating a new hold-out such as seeds 11–15; also collect richer counterfactual or full-information outcomes if feasible.

## HPO cost and selection

The corrected outer HPO evaluated 400 valid configurations over approximately 19.89 wall-clock hours. Final post-HPO champion training took 47.08 seconds. The large cost belongs to repeated model selection, not the final fit, so no further HPO is justified before the formulation is diagnosed and redesigned.

## Test-set status

Seeds 6–10 were a valid sealed test for the completed Phase 1F.0 champion and remain valid evidence for that negative experiment. They are now diagnostic data. They must not be represented as an untouched test set for a redesigned controller. A future redesign must be frozen before any new hold-out trajectories, such as seeds 11–15, are generated or inspected.

## Recommendation

**Redesign the learning target/loss, and plan richer counterfactual/full-information data collection where practical.** Preserve Phase 1F.0 as a valid negative result. Do not tune or retrain Custom NEAT under the current replay formulation.

The CSV files contain the full reward, clipping, prediction, policy concentration, HPO, and OPE decompositions. Plots are descriptive and use trajectories as the inferential unit where resampling is applied.
