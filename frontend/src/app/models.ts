/** Shapes of the API answers (Phase 8). Nothing here is invented by the interface. */
export type Role = 'clinician' | 'viewer';

export interface Session {
  token: string;
  username: string;
  role: Role;
}

export interface LoginResponse {
  access_token: string;
  token_type: string;
  username: string;
  role: Role;
}

export interface PatientClinical {
  age: number;
  sex: 'M' | 'F';
  department: string;
  optype: string;
  approach?: string;
  asa?: number;
  emop?: number;
  bmi?: number;
  operation_duration_min?: number;
  [field: string]: string | number | null | undefined;
}

export interface LabResult {
  name: string;
  result: number;
  time_h: number;
}

export interface Patient {
  id: number;
  reference: string;
  synthetic: boolean;
  created_at: string;
  patient: PatientClinical;
  labs?: LabResult[];
}

export interface Prediction {
  target: string;
  state: string;
  probability: number | null;
  threshold: number;
  above_threshold: boolean | null;
  model: string;
}

export interface RunSummary {
  id: string;
  patient_id: number;
  checkpoint_h: number;
  use_llm: boolean;
  status: string;
  errors: string[];
  model_version: string | null;
  created_at: string;
  finished_at: string | null;
  newer_data_available: boolean;
  predictions: Prediction[];
}

export interface Measured {
  test: string;
  baseline_lab: number | null;
  latest: number;
  latest_time_h: number;
  results_available?: number;
}

export interface Passage {
  ref: number;
  pmcid: string;
  title: string;
  url: string;
  published: string;
  score: number;
  text: string;
}

export interface Statement {
  text: string;
  sources: number[];
  quote: string;
}

export interface Evidence {
  status: 'ok' | 'no_evidence' | 'unverified' | string;
  passages: Passage[];
  statements: Statement[];
  note?: string | null;
}

export interface Finding {
  target: string;
  area: string;
  category: string;
  needs_review: boolean;
  probability: number | null;
  threshold: number;
  measured: Measured[];
  model_explanation: string[];
  evidence: Evidence | null;
}

export interface MissingInformation {
  missing_clinical_fields: string[];
  lab_tests_without_result: string[];
  results_not_yet_available: number;
  warnings: string[];
}

export interface Snapshot {
  checkpoint_h: number;
  latest_results: Record<string, { result: number; time_h: number }>;
  results_available: number;
  results_excluded: number;
}

export interface Report {
  status: string;
  patient_reference: string | null;
  checkpoint_h: number;
  model_version: string;
  summary: string;
  summary_origin: string;
  findings: Finding[];
  snapshot: Snapshot;
  missing_information: MissingInformation;
  conflicting_information: string[];
  verification: { numbers_reproduced: boolean; problems: string[] };
  disclaimer: string;
}

export interface EvidenceRef {
  target: string;
  ref: number;
  pmcid: string;
  title: string;
  url: string;
  published: string;
  score: number;
}

export interface TraceStep {
  tool: string;
  status: string;
  attempts: number;
  duration_ms: number;
}

export interface Review {
  decision: string;
  comment: string;
  reviewer: string;
  created_at: string;
}

export interface Run extends RunSummary {
  snapshot: Snapshot | null;
  report: Report | null;
  evidence: EvidenceRef[];
  trace: TraceStep[];
  review: Review | null;
}

export interface Dashboard {
  patients: number;
  runs_by_status: Record<string, number>;
  monitoring: { id: number; reference: string; latest_run: RunSummary | null }[];
}

export interface ModelInfo {
  model_version: string;
  trained_utc: string;
  lab_turnaround_min: number;
  alert_horizon_h: number | null;
  targets: Record<string, { model: string; threshold: number; calibrated: boolean }>;
  disclaimer: string;
}

export interface Answer {
  origin: string;
  answer: string;
}