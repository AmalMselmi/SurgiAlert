# SurgiAlert

AI-assisted postoperative laboratory-alert monitoring. University research prototype.

> **This is a research prototype. It is not a medical device and is not clinically validated.**
> Alerts are laboratory signals, not diagnoses. The system gives no treatment advice, and a
> healthcare professional must review every result. The review thresholds are operational
> settings of this prototype, not clinically validated limits. Probabilities are model
> estimates, not clinical certainty.

SurgiAlert continues the earlier project SurgPredict. It watches the first 72 hours after
surgery. At fixed checkpoints (6, 12, ... 72 hours after the end of surgery) it uses **only the
information available at that moment** to estimate, for six areas, whether a laboratory alert
will appear, and it estimates one overall serious outcome. It always separates:

- **Predicted risk** (a model estimate)
- **Already-present abnormality** (measured, nothing predicted)
- **Abnormal at baseline** (abnormal before surgery, no new event can be defined)
- **Insufficient information** (missing data: no number is invented)

The six alert areas are kidney, blood, coagulation, electrolytes, liver and glucose. The overall
outcome is in-hospital death or an ICU stay of 7 days or more. The alert window runs from the
checkpoint to hour 168 (day 7).

## Status

| Phase | Content | Status |
|---|---|---|
| 1 | Planning and architecture | done |
| 2 | Data audit and problem definition | done |
| 3 | Temporal snapshot dataset (no future data) | done |
| 4 | Machine-learning models, calibration, turnaround sensitivity | done |
| 5 | Prediction API (FastAPI) with explanations | done |
| 6 | Medical-evidence retrieval (RAG) with citations | done |
| 7 | Controlled LangGraph agent and monitoring report | done |
| 8 | Database, authentication and backend | done |
| 9 | Angular web interface | done |
| 10 | Evaluation (scenarios, groundedness, prompt comparison) | next |
| 11 | Final documentation | planned |

## Architecture

```
frontend/ (Angular)  ->  backend/ (FastAPI + SQLite)  ->  ml/ (LightGBM models, SHAP)
                                      |                ->  agent/ (LangGraph, fixed steps)
                                      |                        |
                                      |                        +->  rag/ (Europe PMC passages, local Ollama)
                                      +->  data/app/surgialert.db
```

- **ml/**: builds the snapshot dataset, trains and calibrates the models, explains predictions.
- **backend/**: prediction API, users and roles, patients, laboratory results, runs, reviews, audit log.
- **rag/**: approved open-access literature (Europe PMC, CC BY or CC0), embeddings, retrieval, cited answers.
- **agent/**: a controlled LangGraph workflow. Fixed code chooses the steps. The language model only
  writes literature sentences, and **it never changes a numerical prediction**. Every step is traced.
- **frontend/**: the web interface (see [docs/frontend.md](docs/frontend.md)).

## Data

- **Main dataset: VitalDB** (public, de-identified, CC BY 4.0). Copy `clinical_data.csv` and
  `lab_data.csv` into `data/raw/vitaldb/`.
- **MIMIC-IV** is restricted and is **not used** at this time. Restricted records are never sent to
  cloud language models or external services.
- **Synthetic demo patients** are invented and marked "Synthetic demo" everywhere.
- **Real research cases** imported from VitalDB are marked "Real VitalDB research case". Their
  outcome columns (death, ICU days, discharge) are never copied into the application.
- Raw data, processed datasets, models' large files, the database and run files are not committed to Git.

## Setup (Windows)

Requirements: Python 3.11 or newer, Node 20.19 or newer (Node 22 tested), npm, and
[Ollama](https://ollama.com) for the local language model.

```cmd
cd /d D:\SurgiAlert
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

The optional parts have their own requirement files: `requirements-ml.txt`,
`requirements-api.txt`, `requirements-db.txt`, `requirements-agent.txt`. Install the ones that
`requirements.txt` does not already include.

Local models (Ollama):

```cmd
ollama pull nomic-embed-text
ollama pull llama3.2:3b
set SURGIALERT_LLM_MODEL=llama3.2:3b
```

No API key is needed and none is stored in the code. All language-model work runs locally.

### Settings (environment variables, all optional)

| Variable | Default | Meaning |
|---|---|---|
| `SURGIALERT_LLM_MODEL` | `qwen3:4b` | Ollama model that writes literature sentences |
| `SURGIALERT_EMBED_MODEL` | `nomic-embed-text` | Ollama embedding model |
| `SURGIALERT_OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama address |
| `SURGIALERT_MIN_SCORE` | `0.55` | Passages scoring lower are treated as "no evidence" |
| `SURGIALERT_DATABASE_URL` | `sqlite:///data/app/surgialert.db` | Database |
| `SURGIALERT_MODEL_DIR` | `artifacts/models/ta60` | Folder of the models the API loads |
| `SURGIALERT_AGENT_TIME_LIMIT` | `600` | Seconds after which the agent stops calling the language model |

## Phase 2: data audit

```cmd
python -m ml.audit.run_audit
```
Writes `docs/phase2_audit_report.md` and `artifacts/audit/phase2_summary.json`.

## Phase 3: snapshot dataset

Each row is a patient at a checkpoint, built only from information available then (specimen
time plus a laboratory delay). The default delay is 60 minutes.

```cmd
python -m ml.build_dataset
python -m ml.build_dataset --turnaround-min 0
python -m ml.build_dataset --turnaround-min 180
python -m ml.validate_dataset
```
Reports: `docs/snapshot_dataset_ta0.md`, `..._ta60.md`, `..._ta180.md`. Patients are split into
train, validation and test by patient, never by row.

## Phase 4: models

Models are chosen with grouped cross-validation on the training patients, calibrated and
thresholded on the validation patients. **The test set is never read during training.**

```cmd
python -m ml.train
python -m ml.compare_runs
```
Output: `artifacts/models/ta60/` (metadata, validation metrics, validation report). To compare
lab-delay settings, build and train the `ta0` and `ta180` datasets with `--data-dir`.

## Phase 5: prediction API and parity check

```cmd
python -m ml.check_parity
uvicorn backend.main:app --reload
```
`check_parity` proves that the API builds the same features as the training dataset. The
interactive API documentation is at http://127.0.0.1:8000/docs.

## Phase 6: medical-evidence retrieval

Approved open-access articles from Europe PMC (CC BY or CC0, 2015 or later). The system never
invents a reference. If nothing suitable is found, it says so.

```cmd
python -m rag.cli search
python -m rag.cli download
python -m rag.cli index
python -m rag.cli ask "What causes postoperative acute kidney injury?" --topic kidney
python -m rag.cli eval
```
`search` lists candidate documents (edit `rag/sources.csv` to approve them). `download` fetches
the approved ones, `index` creates embeddings, `eval` measures retrieval against a keyword
baseline. Source list: `docs/rag_sources.md`. Evaluation: `docs/rag_evaluation.md`.

## Phase 7: controlled agent

```cmd
python -m agent.cli run examples/demo_patient.json --no-llm
python -m agent.cli run examples/demo_patient.json
python -m agent.cli ask "What about the kidney?"
python -m agent.cli graph
```
Without `--no-llm` the local language model writes literature sentences, and each sentence is
checked against its source passage. Steps are retried at most twice, a run has a step limit and
a time limit, and suspicious instructions in the input block the run. The overview text is always
produced by a template, so the language model cannot reverse a finding.

## Phase 8: database and backend

```cmd
python -m backend.manage create-user YOURNAME --role clinician
python -m backend.manage seed-demo
python -m backend.manage import-vitaldb --count 5 --seed 1
uvicorn backend.server:create_server --factory
python -m backend.demo_client YOURNAME --no-llm
```
- Roles: `clinician` (can start runs and review) and `viewer` (read only).
- Passwords are hashed with scrypt. Login tokens are stored hashed and expire after 8 hours.
  Accounts lock after repeated failures. Important actions are written to an audit log.
- API prefix: `/api/v1`. The interface is allowed from `http://localhost:4200` only.
- Reports are drafts: a clinician records a review decision (approve, needs changes, reject).

## Phase 9: web interface

An Angular 21 application with login, dashboard, patient list, patient monitoring page,
72-hour timeline, risk indicators, overall prediction, laboratory trends, missing information,
model explanations, evidence, report with review, prediction history and agent trace.
Details: [docs/frontend.md](docs/frontend.md).

Start it (two windows):

```cmd
cd /d D:\SurgiAlert && .venv\Scripts\activate && uvicorn backend.server:create_server --factory
```
```cmd
cd /d D:\SurgiAlert\frontend && npm install && npm start
```
Open http://localhost:4200. The interface shows only what the backend returns. It has no
mock data and no clinical rules of its own.

## Tests

```cmd
python -m pytest
cd frontend && npm test -- --watch=false
```

## Project layout

```
ml/          dataset, models, metrics, explanations, parity check
rag/         literature retrieval and cited answers
agent/       LangGraph agent, tools, security checks, question answering
backend/     FastAPI app, database models, authentication, administration commands
frontend/    Angular interface
tests/       Python tests
docs/        audit, dataset, retrieval and interface documents
examples/    demo patient and test inputs
artifacts/   trained models and validation reports
data/        raw, processed, rag, agent and app data (not committed)
```

## Safety rules of the project

- No claim that the model diagnoses a complication or recommends treatment.
- No claim that operational laboratory thresholds are clinically validated.
- Predictions use only data available at the checkpoint. Newer data never changes an old run.
- Missing information and uncertainty are always shown.
- The language model never changes a number. No reference or citation is invented.
- Restricted datasets are never uploaded. No API key is stored in the code.

## Known limitations

- Local HTTP only, no database migrations, no user-management screen.
- The "synthetic" flag is a declaration. The system cannot detect whether data is really real.
- Models are trained on VitalDB (one hospital). External validation is not done.
- Real VitalDB cases often show low estimates. This is expected, not an error.
- Evidence quality depends on a small approved corpus and a small local language model.
- The interface has no screen to create patients or add laboratory results (use the CLI or API).
- Not suitable for clinical use.

## Data and licence notes

VitalDB data is released under CC BY 4.0; cite the VitalDB dataset when you use results. The
literature corpus contains only CC BY or CC0 articles, listed in `docs/rag_sources.md`.