import { Component, computed, effect, inject, input, numberAttribute, signal, untracked } from '@angular/core';
import { Router, RouterLink } from '@angular/router';
import {
  CHECKPOINTS, ORIGIN_INFO, describeError, flaggedAreas, formatDate, originOf, patientFacts,
} from '../../format';
import { ModelInfo, Patient, RunSummary } from '../../models';
import { ApiService } from '../../services/api.service';
import { AuthService } from '../../services/auth.service';
import { OriginBadge, StatusBadge } from '../../shared/badges';
import { TimelineChart } from '../../shared/timeline-chart/timeline-chart';

@Component({
  selector: 'app-patient',
  imports: [RouterLink, OriginBadge, StatusBadge, TimelineChart],
  templateUrl: './patient.html',
  styleUrl: './patient.css',
})
export class PatientPage {
  readonly id = input.required({ transform: numberAttribute });
  protected readonly auth = inject(AuthService);
  private readonly api = inject(ApiService);
  private readonly router = inject(Router);

  protected readonly patient = signal<Patient | null>(null);
  protected readonly runs = signal<RunSummary[]>([]);
  protected readonly info = signal<ModelInfo | null>(null);
  protected readonly error = signal<string | null>(null);
  protected readonly checkpoint = signal(24);
  protected readonly useLlm = signal(false);
  protected readonly starting = signal(false);
  protected readonly startError = signal<string | null>(null);
  protected readonly busyRun = signal<string | null>(null);
  protected readonly checkpoints = CHECKPOINTS;

  protected readonly origin = computed(() => originOf(this.patient() ?? { synthetic: true, reference: '' }));
  protected readonly originNote = computed(() => ORIGIN_INFO[this.origin()].note);
  protected readonly facts = computed(() => {
    const patient = this.patient();
    return patient ? patientFacts(patient.patient) : [];
  });
  protected readonly labCount = computed(() => this.patient()?.labs?.length ?? 0);

  constructor() {
    effect(() => {
      const id = this.id();
      untracked(() => this.load(id));
    });
  }

  private load(id: number): void {
    this.patient.set(null);
    this.runs.set([]);
    this.error.set(null);
    this.api.patient(id).subscribe({
      next: (patient) => { if (patient.id === this.id()) this.patient.set(patient); },
      error: (error: unknown) => this.error.set(describeError(error, 'The patient could not be loaded.')),
    });
    this.api.runs(id).subscribe({ next: (runs) => this.runs.set(runs), error: () => undefined });
    this.api.modelInfo().subscribe({ next: (info) => this.info.set(info), error: () => undefined });
  }

  protected start(): void {
    this.starting.set(true);
    this.startError.set(null);
    this.busyRun.set(null);
    this.api.startRun(this.id(), this.checkpoint(), this.useLlm()).subscribe({
      next: (run) => void this.router.navigate(['/runs', run.id]),
      error: (error: unknown) => {
        this.starting.set(false);
        const message = describeError(error, 'The run could not be started.');
        this.busyRun.set(/Run ([0-9a-f]{32})/.exec(message)?.[1] ?? null);
        this.startError.set(message);
      },
    });
  }

  protected openRun(runId: string): void {
    void this.router.navigate(['/runs', runId]);
  }

  protected flagged(run: RunSummary): string {
    const areas = flaggedAreas(run.predictions);
    if (['queued', 'running'].includes(run.status)) return 'in progress';
    return areas.length ? `flagged: ${areas.join(', ')}` : 'no area flagged';
  }
  protected date(iso: string): string {
    return formatDate(iso);
  }
}