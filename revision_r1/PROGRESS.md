# Revision progress log

## Versions of the proposed controller

| Version | Raw results | Tables | Config | CBF disturbance envelope |
|---|---|---|---|---|
| v1 (pre-specified) | `raw/campaign` | `tables` | `configs/selected_config.json` | `gp`: GP lower band, clipped to the assumed set; may exceed the constant bound `d_min` |
| v2 (revised, primary) | `raw/campaign_v2` | `tables_v2` | `configs/selected_config_v2.json` | `gp_tight`: GP lower band capped at `d_min`; the GP can only make the envelope more conservative |

Run v2 with `R1_VER=v2` in front of `campaign.py`, `analyze.py`, `figures.py`.
Comparator arms (zone-MPC, PID, basal-bolus) do not depend on the proposed configuration and are symlinked from `raw/campaign` into `raw/campaign_v2`.

## Why v2 (post hoc change, disclosed in the paper and response)

v1 main evaluation (27 held-out subjects, mixed scenario): TBR70 mean 4.6%, median 3.7%, 12/27 subjects above 4%.
v1 ablations (seed 0, mixed): constant envelope (`abl_cbf_set`) TBR70 0.29% vs 5.46%, TIR -0.85 [-2.86, 1.33];
GP disturbance off (`abl_gp_zero`) TBR70 0% but TIR -12.5; kσ sensitivity: TBR70 23% (kσ 0 or 1), 6.4% (2), 1.5% (3);
7-day drift without the slow baseline (`tau_m=0`): TBR70 0%.
Mechanism: after meals the GP mean and the slow baseline m are positive, so the lower envelope assumed a sustained
glucose-raising disturbance over the 240-min backup horizon and admitted insulin that later caused hypoglycemia.

Diagnosis on tuning subjects only (`exp_diag_env`, 3 subjects x 2 scenarios x 2 seeds):

| Variant | TIR | TBR70 | TAR180 | LBGI |
|---|---|---|---|---|
| gp (v1) | 89.91 | 0.92 | 9.17 | 0.46 |
| gp_cap (cap at min(m,0)) | 89.50 | 0.65 | 9.85 | 0.37 |
| gp_tight (cap at d_min) | 88.62 | 0.33 | 11.05 | 0.27 |
| set (constant d_min) | 88.62 | 0.33 | 11.05 | 0.27 |
| tau_m = 0 | 84.60 | 0.00 | 15.40 | 0.06 |

Decision (author, 2026-10-21): adopt `gp_tight`. Design principle for the paper: data-driven estimates may only tighten
the certified disturbance set; loosening it would require supervisory approval (e.g. clinician or a validated detector).
The selection used tuning subjects only, but it was motivated by evaluation-set ablations; this is stated in the paper.
v1 results are retained and reported as the pre-specified configuration.

## v2 results (2026-10-21; tables in `tables_v2`, figures in `figures_v2`)

Main, 27 held-out subjects x 3 seeds, proposed vs zone-MPC (paired diff, 95% cluster-bootstrap CI):
- meals: TIR 76.9 vs 53.1 (+23.8 [17.6, 30.6]); TBR70 0.08 vs 8.0 (-7.9 [-14.5, -2.4]); TBR54 0.00 vs 5.0.
- mixed: TIR 73.6 vs 51.4 (+22.2 [16.3, 28.6]); TBR70 0.26 vs 8.7 (-8.4 [-15.5, -2.8]); TBR54 0.00 vs 5.8.
- No subject above 4% TBR70 (max 1.5%, child#010); no subject with TBR54 > 1%.
- vs basal-bolus oracle (announced meals): TIR -12.4 [-17.3, -6.7] (mixed); HBGI higher for all 27 subjects.
Ablation (mixed, seed 0): no CBF TBR70 15.4%; uncapped GP envelope TBR70 5.5%; GP off TIR -12.7;
the capped envelope equals the constant set in all runs (the GP band never fell below d_min), so the GP contributes
through the NMPC prediction mean, not through the safety envelope. Shield and mode detection: < 1 point.
Robustness (mixed): CGM faults, pump error/occlusion, solver failures, close meals, oob: TBR70 <= 1.0%.
Model mismatch is the weak point: controller model underestimates insulin sensitivity by 30% (isens70: V_mx, k_p3 at 70% of true) TBR70 6.6%; population model 3.1%.
7-day drift: TBR70 0.0% every day (proposed), zone-MPC 11.0%.
