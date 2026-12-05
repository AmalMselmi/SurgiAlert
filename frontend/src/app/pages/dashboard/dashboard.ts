import { Component, computed, inject, signal } from '@angular/core';
import { RouterLink } from '@angular/router';
import { describeError, flaggedAreas, formatDate, statusInfo } from '../../format';
import { Dashboard } from '../../models';
import { ApiService } from '../../services/api.service';
import { StatusBadge } from '../../shared/badges';
import { Legend } from '../../shared/legend/legend';

@Component({
  selector: 'app-dashboard',
  imports: [RouterLink, StatusBadge, Legend],
  templateUrl: './dashboard.html',
  styleUrl: './dashboard.css',
})
export class DashboardPage {
  private readonly api = inject(ApiService);
  protected readonly data = signal<Dashboard | null>(null);
  protected readonly error = signal<string | null>(null);

  protected readonly rows = computed(() =>
    (this.data()?.monitoring ?? []).map((m) => ({
      id: m.id, reference: m.reference, run: m.latest_run,
      flagged: m.latest_run ? flaggedAreas(m.latest_run.predictions) : [],
    })));
  protected readonly totalRuns = computed(() =>
    Object.values(this.data()?.runs_by_status ?? {}).reduce((a, b) => a + b, 0));
  protected readonly waiting = computed(() => this.data()?.runs_by_status['pending_review'] ?? 0);
  protected readonly statusRows = computed(() =>
    Object.entries(this.data()?.runs_by_status ?? {}).map(([status, count]) => ({ status, count })));

  constructor() {
    this.api.dashboard().subscribe({
      next: (data) => this.data.set(data),
      error: (error: unknown) => this.error.set(describeError(error, 'The dashboard could not be loaded.')),
    });
  }

  protected date(iso: string | null): string {
    return formatDate(iso);
  }
  protected isDone(status: string): boolean {
    return statusInfo(status).tone !== 'wait' && !['failed', 'blocked', 'invalid_data'].includes(status);
  }
}