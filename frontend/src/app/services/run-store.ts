import { DestroyRef, Injectable, inject, signal } from '@angular/core';
import { ModelInfo, Patient, Run } from '../models';
import { UNFINISHED, describeError } from '../format';
import { ApiService } from './api.service';

const POLL_MS = 3000;

/** Holds the run shown on the run pages and refreshes it while the agent is working. */
@Injectable()
export class RunStore {
  private readonly api = inject(ApiService);
  readonly run = signal<Run | null>(null);
  readonly patient = signal<Patient | null>(null);
  readonly info = signal<ModelInfo | null>(null);
  readonly error = signal<string | null>(null);
  readonly loading = signal(true);
  private timer: ReturnType<typeof setTimeout> | undefined;
  private current = '';

  constructor() {
    inject(DestroyRef).onDestroy(() => this.stop());
  }

  load(runId: string): void {
    this.stop();
    this.current = runId;
    this.run.set(null);
    this.patient.set(null);
    this.error.set(null);
    this.loading.set(true);
    this.fetch(true);
  }

  setRun(run: Run): void {
    this.run.set(run);
  }

  private stop(): void {
    if (this.timer !== undefined) clearTimeout(this.timer);
    this.timer = undefined;
  }

  private fetch(first: boolean): void {
    const id = this.current;
    this.api.run(id).subscribe({
      next: (run) => {
        if (id !== this.current) return;
        this.run.set(run);
        this.loading.set(false);
        if (first) this.loadContext(run.patient_id);
        if (UNFINISHED.includes(run.status)) {
          this.timer = setTimeout(() => this.fetch(false), POLL_MS);
        } else if (!first) {
          this.loadContext(run.patient_id); // refresh the laboratory data once it has finished
        }
      },
      error: (error: unknown) => {
        if (id !== this.current) return;
        this.loading.set(false);
        this.error.set(describeError(error, 'The run could not be loaded.'));
      },
    });
  }

  private loadContext(patientId: number): void {
    this.api.patient(patientId).subscribe({
      next: (patient) => this.patient.set(patient),
      error: () => undefined, // the run pages still work without the patient record
    });
    if (!this.info()) {
      this.api.modelInfo().subscribe({ next: (info) => this.info.set(info), error: () => undefined });
    }
  }
}