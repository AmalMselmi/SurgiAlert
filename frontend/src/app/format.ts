/** Labels, classification of results and small formatting helpers. No clinical numbers live here. */
import { HttpErrorResponse } from '@angular/common/http';
import { Patient, PatientClinical, Prediction } from './models';

export const CHECKPOINTS = [6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72];
export const ALERT_TARGETS = ['kidney', 'blood', 'coagulation', 'electrolytes', 'liver', 'glucose'];
export const OVERALL_TARGET = 'death_or_icu_long';
export const ALL_TARGETS = [...ALERT_TARGETS, OVERALL_TARGET];

export const TARGET_LABELS: Record<string, string> = {
  kidney: 'Kidney', blood: 'Blood', coagulation: 'Coagulation', electrolytes: 'Electrolytes',
  liver: 'Liver', glucose: 'Glucose', death_or_icu_long: 'Serious outcome',
};

/** Laboratory tests behind each alert area (same list as the model's alert rules). */
export const AREA_TESTS: Record<string, string[]> = {
  kidney: ['cr'], blood: ['hb'], coagulation: ['plt', 'ptinr'],
  electrolytes: ['k', 'na', 'ica'], liver: ['tbil'], glucose: ['gluc'],
};

export const TEST_NAMES: Record<string, string> = {
  hb: 'Hemoglobin', hct: 'Hematocrit', wbc: 'White cells', plt: 'Platelets',
  ptinr: 'INR', ptsec: 'PT (seconds)', 'pt%': 'PT (%)', aptt: 'aPTT', fib: 'Fibrinogen',
  cr: 'Creatinine', bun: 'Urea nitrogen', gfr: 'GFR', na: 'Sodium', k: 'Potassium',
  cl: 'Chloride', ica: 'Ionized calcium', p: 'Phosphorus', gluc: 'Glucose', ast: 'AST',
  alt: 'ALT', tbil: 'Total bilirubin', tprot: 'Total protein', alb: 'Albumin', crp: 'CRP',
  ph: 'pH', po2: 'pO2', pco2: 'pCO2', hco3: 'HCO3', sao2: 'SaO2', lac: 'Lactate',
};

/** Units are shown only where the alert rules state them. */
export const TEST_UNITS: Record<string, string> = {
  hb: 'g/dL', plt: '×1000/µL', ptinr: 'INR', k: 'mmol/L', na: 'mmol/L', ica: 'mmol/L',
  tbil: 'mg/dL', gluc: 'mg/dL', cr: 'mg/dL',
};

export const LAB_GROUPS: { title: string; tests: string[] }[] = [
  { title: 'Kidney', tests: ['cr', 'bun', 'gfr'] },
  { title: 'Blood', tests: ['hb', 'hct', 'wbc'] },
  { title: 'Coagulation', tests: ['plt', 'ptinr', 'ptsec', 'pt%', 'aptt', 'fib'] },
  { title: 'Electrolytes', tests: ['k', 'na', 'ica', 'cl', 'p'] },
  { title: 'Liver and protein', tests: ['tbil', 'ast', 'alt', 'tprot', 'alb'] },
  { title: 'Glucose', tests: ['gluc'] },
  { title: 'Other', tests: ['crp', 'ph', 'po2', 'pco2', 'hco3', 'sao2', 'lac'] },
];

export type Kind = 'present' | 'above' | 'below' | 'baseline' | 'insufficient';

export const KIND_INFO: Record<Kind, { label: string; glyph: string; meaning: string }> = {
  present: {
    label: 'Already present (measured)', glyph: '■',
    meaning: 'The laboratory criterion is already met in the measured results. Nothing is predicted.',
  },
  above: {
    label: 'Predicted risk above review threshold', glyph: '▲',
    meaning: 'A model estimate, not a measurement. It is above this prototype’s review threshold.',
  },
  below: {
    label: 'Predicted risk below review threshold', glyph: '▽',
    meaning: 'A model estimate below the review threshold. This does not mean there is no risk.',
  },
  baseline: {
    label: 'Abnormal before surgery (not predicted)', glyph: '◆',
    meaning: 'The value was already abnormal before surgery, so no new event can be predicted.',
  },
  insufficient: {
    label: 'Not enough information (not predicted)', glyph: '?',
    meaning: 'Data are missing, so the system makes no prediction instead of guessing.',
  },
};

export function kindOf(p: Pick<Prediction, 'state' | 'above_threshold'> & Partial<Prediction>): Kind {
  switch (p.state) {
    case 'already_present': return 'present';
    case 'abnormal_at_baseline': return 'baseline';
    case 'at_risk': return p.above_threshold ? 'above' : 'below';
    default: return 'insufficient';
  }
}

export function isFlagged(p: Prediction): boolean {
  const kind = kindOf(p);
  return kind === 'present' || kind === 'above';
}

export function flaggedAreas(predictions: Prediction[]): string[] {
  return predictions.filter(isFlagged).map((p) => TARGET_LABELS[p.target] ?? p.target);
}

export function percent(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined) return '–';
  const pct = value * 100;
  return pct > 0 && pct < 0.1 ? '<0.1%' : `${pct.toFixed(digits)}%`;
}

export function number1(value: number | null | undefined): string {
  if (value === null || value === undefined) return '–';
  return Number.isInteger(value) ? String(value) : value.toFixed(1);
}

export function timeLabel(hours: number): string {
  const h = Math.abs(Math.round(hours * 10) / 10);
  return hours < 0 ? `${h} h before end of surgery` : `${h} h after end of surgery`;
}

export function formatDate(iso: string | null | undefined): string {
  if (!iso) return '–';
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? '–' : date.toLocaleString('en-GB', {
    day: '2-digit', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit',
  });
}

export type Origin = 'synthetic' | 'vitaldb' | 'research';

export function originOf(p: Pick<Patient, 'synthetic' | 'reference'>): Origin {
  if (p.synthetic) return 'synthetic';
  return p.reference.startsWith('VITALDB-') ? 'vitaldb' : 'research';
}

export const ORIGIN_INFO: Record<Origin, { label: string; note: string }> = {
  synthetic: {
    label: 'Synthetic demo',
    note: 'Invented demonstration patient. The values do not come from a real person.',
  },
  vitaldb: {
    label: 'Real VitalDB research case',
    note: 'Real, de-identified case from the public VitalDB dataset. Not a patient in care.',
  },
  research: {
    label: 'Real research case',
    note: 'De-identified research data. Not a patient in care.',
  },
};

export const STATUS_INFO: Record<string, { label: string; tone: string; text: string }> = {
  queued: { label: 'Queued', tone: 'wait', text: 'Waiting for the agent to start.' },
  running: { label: 'Running', tone: 'wait', text: 'The agent is working. This page updates by itself.' },
  pending_review: {
    label: 'Draft: awaiting human review', tone: 'warn',
    text: 'A healthcare professional must review this draft.',
  },
  approved: { label: 'Reviewed: approved', tone: 'ok', text: 'A reviewer approved this draft.' },
  rejected: { label: 'Reviewed: rejected', tone: 'bad', text: 'A reviewer rejected this draft.' },
  needs_changes: {
    label: 'Reviewed: needs changes', tone: 'warn', text: 'A reviewer asked for changes.',
  },
  blocked: {
    label: 'Blocked', tone: 'bad', text: 'The input contained suspicious instructions. Nothing was predicted.',
  },
  invalid_data: { label: 'Invalid data', tone: 'bad', text: 'The data did not pass validation.' },
  failed: { label: 'Failed', tone: 'bad', text: 'The run failed. No result should be used.' },
};

export function statusInfo(status: string) {
  return STATUS_INFO[status] ?? { label: status, tone: 'info', text: '' };
}

export const UNFINISHED = ['queued', 'running'];

export const ANSWER_ORIGIN: Record<string, string> = {
  report: 'Answered from this report',
  literature: 'Answered from retrieved literature (quotes checked)',
  refused: 'Not answered: this system gives no diagnosis or treatment advice',
};

/** Friendly names for model feature names such as lab_hb or intraop_ebl. */
const FEATURE_NAMES: Record<string, string> = {
  intraop_ebl: 'Intra-operative blood loss', intraop_uo: 'Intra-operative urine output',
  intraop_rbc: 'Red cells given during surgery', intraop_ffp: 'Plasma given during surgery',
  intraop_crystalloid: 'Crystalloid fluid during surgery', op_duration_min: 'Operation duration (min)',
  asa: 'ASA class', age: 'Age', bmi: 'BMI', checkpoint_h: 'Checkpoint (hours)', emop: 'Emergency operation',
};

export function featureLabel(feature: string): string {
  if (FEATURE_NAMES[feature]) return FEATURE_NAMES[feature];
  const lab = /^lab_([a-z0-9%]+)(?:_(.+))?$/.exec(feature);
  if (lab) {
    const name = TEST_NAMES[lab[1]] ?? lab[1];
    return lab[2] ? `${name} (lab, ${lab[2].replace(/_/g, ' ')})` : `${name} (lab)`;
  }
  const pre = /^preop_(.+)$/.exec(feature);
  if (pre) return `${TEST_NAMES[pre[1]] ?? pre[1]} (before surgery)`;
  return feature.replace(/_/g, ' ');
}

export interface ParsedExplanation {
  feature: string;
  label: string;
  value: string;
  effect: 'raises' | 'lowers';
}

/** "lab_hb (value: 8.4) raises the model score" becomes a structured row. */
export function parseExplanation(line: string): ParsedExplanation | null {
  const match = /^(\S+) \(value: (.+)\) (raises|lowers) the model score$/.exec(line);
  if (!match) return null;
  return {
    feature: match[1], label: featureLabel(match[1]), value: match[2],
    effect: match[3] as 'raises' | 'lowers',
  };
}

export function safeUrl(url: string): string | null {
  return /^https:\/\//i.test(url) ? url : null;
}

export function describeError(error: unknown, fallback = 'Something went wrong.'): string {
  if (!(error instanceof HttpErrorResponse)) return fallback;
  if (error.status === 0) {
    return 'Cannot reach the server. Start it with: uvicorn backend.server:create_server --factory';
  }
  const detail: unknown = error.error?.detail;
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) {
    return detail.map((d: { msg?: string }) => d.msg ?? '').filter(Boolean).join(' ') || fallback;
  }
  if (error.status === 401) return 'Your session ended. Log in again.';
  if (error.status === 403) return 'Your account is not allowed to do this.';
  if (error.status === 404) return 'Not found.';
  return fallback;
}

export function patientFacts(p: PatientClinical): [string, string][] {
  const facts: [string, string | null][] = [
    ['Age / sex', `${p.age} / ${p.sex}`],
    ['Department', p.department],
    ['Operation type', p.optype],
    ['Approach', p.approach ?? null],
    ['ASA class', p.asa === undefined ? null : String(p.asa)],
    ['Emergency', p.emop === undefined ? null : p.emop === 1 ? 'yes' : 'no'],
    ['BMI', p.bmi === undefined ? null : number1(p.bmi)],
    ['Operation duration', p.operation_duration_min === undefined ? null
      : `${Math.round(p.operation_duration_min)} min`],
  ];
  return facts.filter((f): f is [string, string] => f[1] !== null && f[1] !== '');
}