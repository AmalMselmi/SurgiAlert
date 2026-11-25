# SurgiAlert - Exact prediction problem

Status: **FROZEN on 25 November 2026 (Phase 2b).** Any later change needs a written
reason and a full re-run of the evaluation. Targets, checkpoints, alert definitions and
the test set are never changed to improve a score.

## 1. What we estimate
For a patient still in hospital at checkpoint `t` (6, 12, ..., 72 hours after the end of
surgery) we estimate seven risks about what happens AFTER `t`:
- six organ-system alerts: kidney, blood, coagulation, electrolytes, liver, glucose;
- one overall outcome: death or an ICU stay of 7 days or more.

This is a research prototype. It does not diagnose and does not recommend treatment. The
alerts are LABORATORY signals, not confirmed complications.

## 2. Time zero and checkpoints
- Time zero (t0) = end of surgery (`opend`). Checkpoints: 6, 12, ..., 72 hours after t0.
- Code: `ml/timeline.py`.

## 3. Who is in the snapshot of checkpoint t
Only patients still in hospital at `t` (discharge or death after `t`). Cases with a corrupt
discharge time (27) are never eligible.

## 4. What information may enter the snapshot of checkpoint t
| Information | Rule |
|---|---|
| Demographics, pre-operative status and labs | Always allowed. |
| Intra-operative summaries | Allowed (known at end of surgery). |
| Post-operative labs | Only if specimen time + assumed turnaround <= t. |
| Discharge time, ICU days, death flag, alert events | NEVER features. |
| Anything recorded after t | NEVER allowed. |

Assumption: lab turnaround = 60 minutes (VitalDB stores the specimen time, not the result
time). Phase 4 repeats the evaluation with 0 and 180 minutes.

## 5. The seven outputs
Overall outcome (code: `ml/targets.py`): `death_or_icu_long` = in-hospital death OR ICU >= 7
days. Secondary: `death`, `long_stay` (>= 14 days).

Organ-system alerts (code: `ml/alerts.py`). Operational laboratory rules, first result in
the first 7 days after surgery, taken during the hospital stay:

| Alert | Rule |
|---|---|
| kidney | creatinine rise >= 0.3 mg/dL within 48 h, or >= 1.5 x baseline |
| blood | hemoglobin < 8 g/dL |
| coagulation | platelets < 100 x1000/mcL, or INR >= 1.5 |
| electrolytes | potassium >= 5.5 or <= 3.0; sodium <= 130 or >= 150; ionized calcium < 1.0 mmol/L |
| liver | total bilirubin >= 3 mg/dL |
| glucose | glucose >= 250 mg/dL |

The kidney rule is a simplified KDIGO-style creatinine criterion. All thresholds are
operational choices, not clinically validated, and ideally a clinician reviews them.

## 6. The "abnormal at baseline" rule
Baseline = last result before the end of surgery (lab table first; if none, the
pre-operative value in the clinical table, available for creatinine, hemoglobin, platelets,
potassium, sodium and glucose). If the baseline is already in the alert range, the patient is
marked `abnormal_at_baseline` and not scored as a new alert for that component. If there is
no baseline, the patient is `unknown_baseline` and not scored. The kidney alert is relative to
baseline, so it has no "abnormal at baseline" state.

## 7. Detection versus prediction
An alert is `already present` at checkpoint `t` when `event_h + turnaround <= t`. Those
patients are shown as "present" and are NOT prediction examples for that checkpoint.

Planned label rule for Phase 3 (to be implemented and tested there): a prediction example is
positive when the alert is first known after `t`; it is negative only when the patient has at
least one post-operative result of the alert's tests after `t` without an alert. Patients with
no later result are left out (unobserved). This is a documented bias: patients who get more
labs are often sicker. The prediction horizon (until day 7, or the next 48 hours) is decided at
the start of Phase 3, before any model is trained.

## 8. Known limits (to repeat in the report)
- Alerts and outcomes are not clinical diagnoses. Thresholds are operational.
- `icu_days` is not documented in the shipped parameter file and has no start time.
- Few events: about 121 death-or-ICU events and 57 deaths, so confidence intervals are wide.
- The liver alert covers fewer patients: there is no pre-operative bilirubin in the clinical
  table, so about 2,200 patients have an unknown baseline.
- Results dated after discharge are ignored. Lab turnaround is an assumption.
- Early checkpoints have few post-operative labs; predictions then rely on pre- and
  intra-operative information.

## 9. Splitting rule
- Split by patient (`subjectid`); all checkpoints of a patient stay in one partition.
- A final test set is set aside first and evaluated once.
- Imputation, scaling and feature selection are fitted on training data only.

## 10. Not in scope
Clinical notes (VitalDB has none), intra-operative waveforms, infection/sepsis and
respiratory alerts (VitalDB cannot support them reliably), and MIMIC-IV (optional external
validation if access arrives in time).