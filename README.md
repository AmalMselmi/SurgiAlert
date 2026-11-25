# SurgiAlert

AI-assisted postoperative risk monitoring (university research prototype, not a medical device).

Status: Phase 2 (data audit and problem definition).

## Setup (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Data
Copy `clinical_data.csv` and `lab_data.csv` (VitalDB, CC BY 4.0) into `data/raw/vitaldb/`.
Raw data is never committed to Git.

## Run the Phase 2 audit and the tests
```powershell
python -m ml.audit.run_audit
python -m pytest
```
The audit writes `docs/phase2_audit_report.md` and `artifacts/audit/phase2_summary.json`.
