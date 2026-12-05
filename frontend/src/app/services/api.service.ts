import { HttpClient } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable } from 'rxjs';
import { API_URL } from '../config';
import { Answer, Dashboard, ModelInfo, Patient, Run, RunSummary } from '../models';

/** One method per endpoint. The interface never creates predictions itself. */
@Injectable({ providedIn: 'root' })
export class ApiService {
  private readonly http = inject(HttpClient);

  dashboard(): Observable<Dashboard> {
    return this.http.get<Dashboard>(`${API_URL}/dashboard`);
  }

  patients(limit = 200): Observable<Patient[]> {
    return this.http.get<Patient[]>(`${API_URL}/patients`, { params: { limit } });
  }

  patient(id: number): Observable<Patient> {
    return this.http.get<Patient>(`${API_URL}/patients/${id}`);
  }

  runs(patientId: number): Observable<RunSummary[]> {
    return this.http.get<RunSummary[]>(`${API_URL}/patients/${patientId}/runs`);
  }

  run(id: string): Observable<Run> {
    return this.http.get<Run>(`${API_URL}/runs/${encodeURIComponent(id)}`);
  }

  startRun(patientId: number, checkpointH: number, useLlm: boolean) {
    return this.http.post<{ id: string; status: string }>(
      `${API_URL}/patients/${patientId}/runs`, { checkpoint_h: checkpointH, use_llm: useLlm });
  }

  review(runId: string, decision: string, comment: string): Observable<Run> {
    return this.http.post<Run>(`${API_URL}/runs/${encodeURIComponent(runId)}/review`,
      { decision, comment });
  }

  ask(runId: string, question: string): Observable<Answer> {
    return this.http.post<Answer>(`${API_URL}/runs/${encodeURIComponent(runId)}/questions`,
      { question });
  }

  modelInfo(): Observable<ModelInfo> {
    return this.http.get<ModelInfo>(`${API_URL}/model-info`);
  }
}