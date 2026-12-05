import { Component, computed, inject } from '@angular/core';
import { formatDate } from '../../format';
import { RunStore } from '../../services/run-store';

@Component({
  selector: 'app-run-trace',
  templateUrl: './run-trace.html',
  styleUrl: './run-trace.css',
})
export class RunTrace {
  private readonly store = inject(RunStore);
  protected readonly run = this.store.run;
  private readonly longest = computed(() =>
    Math.max(1, ...(this.store.run()?.trace ?? []).map((s) => s.duration_ms)));

  protected share(ms: number): number {
    return (ms / this.longest()) * 100;
  }
  protected date(iso: string | null): string {
    return formatDate(iso);
  }
}