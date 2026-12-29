# Original results behind the dissertation tables

These are the summary files written by the original experiments (September and October 2026). They support the values reported in subsection 21.2. They are not produced by the code in this repository: new runs go to `results/`, and the repeated check of the cleaned code is in `reproduced_results/`.

The files are exact copies with renamed files and one edit: the author's local folder path was removed from the columns that point to source records. No number was changed. Paths that start with `runs/` or `artifacts/` refer to the original project folder, which is not published because of its size (about 39 GB, mostly step-by-step logs).

| Dissertation | Files | Original run | What to look at |
|---|---|---|---|
| Table 21.2.5-1 | `table_21_15/` | 14 Sept 2026 (11:34, 11:36, 14:55) | `start_penalty`, `final_penalty`, `evaluations_used` |
| Table 21.2.5-2 | `table_21_16/row_1.csv`, `row_2.csv`, `row_3.csv` | 15 Sept (12:51), 28 Sept (15:38, 16:42) | `total_penalty` for each `method_name` |
| Table 21.2.6-1, figure 21.2.6-1 | `table_21_17/strong_*.csv`, `weak_*.csv` | 30 Sept (11:15, 15:13) | mean of `final_penalty` by `method`; `*_paired.csv` holds the statistical tests |
| Table 21.2.6-1, linear model | `table_21_17/linucb_*.csv` | 2 Oct (00:41, 08:41) | `alns_contextual_linucb`; 85 improvements in 1,928 selections with the strong start |
| Section 21.2.6, choice by predicted result only | `table_21_17/linear_greedy_weak_*.csv` | 2 Oct (14:05) | mean 16,329.4 over five runs |
| Section 21.2.6, repeated comparison | `table_21_17/repeat_*.csv` | 1 Oct (09:39, 15:35) | `alns` and `alns_uniform` |
| Table 21.2.7-1 | `table_21_18/` | 3 and 4 Oct | `custom_neat` (NEADS) and `disjoint_ridge` (linear model) |
| Table 21.2.7-2 | `table_21_19/` | 11 Oct | `uniform`, `population_030_partial_100_g060` (strong start), best model for the weak start; lowest results 8,512 and 8,397 |
| Table 21.2.7-3 | `table_21_20/` | October 2026 | policies `scratch_no_pso_*`, `scratch_short_pso_*`, `uniform` |
| Table 21.2.7-4 | `table_21_21/` | October 2026 | policies `scratch_no_pso_g06`, `robust_multiseed_g12`, `uniform` |
| Table 21.2.8-1 | `table_21_22/` | October 2026 | sequences A, B, C and D |
| Tables 21.2.8-2 and 21.2.8-3 | `table_21_23_and_21_24/` | 28 Oct 2026 | all ten independent runs |

Method names in the files: `alns_uniform` / `uniform` is uniform selection, `alns` is selection by accumulated result, `alns_contextual_linucb` is the linear model, `vns` and `local_branching` are the stand-alone searches, and Custom NEAT is NEADS.

## Not covered by these files

- Table 21.2.5-1, first row (penalty 243,418).
- Section 21.2.7, second stage: the mean improvement of about 728 and 1,126 points.
- Section 21.2.6: the files show how often each action was selected, but not the moment after which it stopped bringing improvements.
- The rosters themselves. Only their penalties and fingerprints are listed here.

`tests/test_original_results.py` compares the main table values with these files.
