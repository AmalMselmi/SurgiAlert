# SurgiAlert web interface (Phase 9)

Angular 21 single-page application in `frontend/`. It only displays what the backend API
returns. It never creates predictions, thresholds or clinical rules.

## Requirements
- Node 20.19 or newer (tested with Node 22.13) and npm
- The backend running on http://127.0.0.1:8000 (`uvicorn backend.server:create_server --factory`)
- At least one user (`python -m backend.manage create-user NAME`)

## Run
```cmd
cd /d D:\SurgiAlert\frontend
npm install
npm start
```
Open http://localhost:4200 (the backend only allows this origin).

## Test and build
```cmd
npm test -- --watch=false
npm run build
```

## Structure
Every component has its own folder with three files: `.ts` (logic), `.html` (display),
`.css` (styles).

| Folder | Content |
|---|---|
| `src/app/pages/` | one folder per page |
| `src/app/shared/` | reusable parts: risk card, timeline chart, lab chart, legend, badges |
| `src/app/services/` | API calls, login, route guard, state of the open run |
| `src/app/models.ts` | types of the API answers |
| `src/app/format.ts` | labels, result categories, formatting helpers (no clinical numbers) |

## Pages (master prompt, Phase 9)
| Required page | Where |
|---|---|
| 1 Login | `/login` |
| 2 Dashboard | `/dashboard` |
| 3 Patient list | `/patients` |
| 4 Patient monitoring | `/patients/:id` |
| 5 72-hour timeline | on the patient page |
| 6 Risk indicators (six alert areas) | run tab "Risk indicators" |
| 7 Overall serious-outcome prediction | run tab "Risk indicators", separate card |
| 8 Laboratory trends | run tab "Laboratory trends" |
| 9 Missing information | run tab "Missing information" |
| 10 Model explanations | run tab "Model explanations" |
| 11 Medical evidence and citations | run tab "Medical evidence" |
| 12 Monitoring report | run tab "Report and review" |
| 13 Prediction history | `/patients/:id/history` |
| 14 Agent execution trace | run tab "Agent trace" |

## Result categories
The interface keeps five kinds of result visibly different (shape, text and border, never
colour alone):

| Kind | Meaning |
|---|---|
| Predicted risk above review threshold | model estimate above this prototype's threshold |
| Predicted risk below review threshold | model estimate below the threshold (not "no risk") |
| Already present (measured) | the laboratory criterion is met; nothing is predicted |
| Abnormal before surgery (not predicted) | baseline abnormality; no new event can be defined |
| Not enough information (not predicted) | data missing; no number is shown |

## Safety rules implemented
- A permanent banner states: research prototype, not a medical device, not clinically validated.
- Every patient is labelled "Synthetic demo" or "Real VitalDB research case".
- No mock or fallback data: if the server is unreachable, an error is shown.
- Laboratory results that arrive after the checkpoint are drawn hollow and marked as not used.
- Thresholds are labelled as operational settings, not clinically validated limits.
- Probabilities are labelled as calibrated or uncalibrated model estimates, never as certainty.
- Missing information has its own tab and is never hidden.
- Evidence links must be https; if no evidence is found, the page says so.
- Review approval records that a person read the draft; it does not validate the model.
- Viewer accounts can read results but cannot start runs or review.
- The login token is kept in sessionStorage (cleared when the tab is closed).

## Known limitations
- Tested with unit tests and a headless Chromium run on Linux, not on every browser.
- No screen to create patients or add laboratory results (use the CLI or API).
- Local HTTP only; not suitable for hospital use without HTTPS and a hardened deployment.
- A review is stored in the database; it does not resume the agent graph.
- Real VitalDB cases often show low estimates, which is expected.