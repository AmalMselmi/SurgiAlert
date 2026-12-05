import { Component, computed, inject } from '@angular/core';
import { TARGET_LABELS, percent, safeUrl } from '../../format';
import { Finding } from '../../models';
import { RunStore } from '../../services/run-store';

@Component({
  selector: 'app-run-evidence',
  templateUrl: './run-evidence.html',
  styleUrl: './run-evidence.css',
})
export class RunEvidence {
  private readonly store = inject(RunStore);
  protected readonly report = computed(() => this.store.run()?.report ?? null);
  protected readonly flagged = computed(() =>
    (this.report()?.findings ?? []).filter((f) => f.needs_review));

  protected label(f: Finding): string {
    return `${TARGET_LABELS[f.target] ?? f.area}: ${f.category}`;
  }
  protected link = safeUrl;
  protected score(value: number): string {
    return percent(value, 0);
  }
}