import { Component, computed, effect, inject, input, untracked } from '@angular/core';
import { RouterLink, RouterLinkActive, RouterOutlet } from '@angular/router';
import { UNFINISHED, formatDate, originOf, statusInfo } from '../../format';
import { RunStore } from '../../services/run-store';
import { OriginBadge, StatusBadge } from '../../shared/badges';

@Component({
  selector: 'app-run-shell',
  imports: [RouterLink, RouterLinkActive, RouterOutlet, StatusBadge, OriginBadge],
  providers: [RunStore],
  templateUrl: './run-shell.html',
})
export class RunShell {
  readonly runId = input.required<string>();
  protected readonly store = inject(RunStore);
  protected readonly tabs = [
    { path: 'risks', label: 'Risk indicators' }, { path: 'labs', label: 'Laboratory trends' },
    { path: 'missing', label: 'Missing information' }, { path: 'explanations', label: 'Model explanations' },
    { path: 'evidence', label: 'Medical evidence' }, { path: 'report', label: 'Report and review' },
    { path: 'trace', label: 'Agent trace' },
  ];
  protected readonly info = computed(() => statusInfo(this.store.run()?.status ?? ''));
  protected readonly tone = computed(() => this.info().tone);
  protected readonly waiting = computed(() => UNFINISHED.includes(this.store.run()?.status ?? ''));
  protected readonly text = computed(() => this.info().text);
  protected readonly reference = computed(() => this.store.patient()?.reference ?? 'patient');
  protected readonly origin = computed(() => originOf(this.store.patient() ?? { synthetic: true, reference: '' }));

  constructor() {
    effect(() => {
      const id = this.runId();
      untracked(() => this.store.load(id));
    });
  }

  protected date(iso: string): string {
    return formatDate(iso);
  }
}