import { Component, effect, inject, input, numberAttribute, signal, untracked } from '@angular/core';
import { RouterLink } from '@angular/router';
import {
  ALL_TARGETS, KIND_INFO, TARGET_LABELS, describeError, formatDate, kindOf, percent,
} from '../../format';
import { Prediction, RunSummary } from '../../models';
import { ApiService } from '../../services/api.service';
import { StatusBadge } from '../../shared/badges';

interface Cell { glyph: string; text: string; tip: string; cls: string }

@Component({
  selector: 'app-history',
  imports: [RouterLink, StatusBadge],
  templateUrl: './history.html',
  styleUrl: './history.css',
})
export class HistoryPage {
  readonly id = input.required({ transform: numberAttribute });
  private readonly api = inject(ApiService);
  protected readonly runs = signal<RunSummary[]>([]);
  protected readonly reference = signal('patient');
  protected readonly loaded = signal(false);
  protected readonly error = signal<string | null>(null);
  protected readonly targets = ALL_TARGETS;

  constructor() {
    effect(() => {
      const id = this.id();
      untracked(() => {
        this.api.patient(id).subscribe({ next: (p) => this.reference.set(p.reference), error: () => undefined });
        this.api.runs(id).subscribe({
          next: (runs) => { this.runs.set(runs); this.loaded.set(true); },
          error: (error: unknown) => this.error.set(describeError(error, 'The history could not be loaded.')),
        });
      });
    });
  }

  protected label(target: string): string {
    return TARGET_LABELS[target] ?? target;
  }
  protected date(iso: string): string {
    return formatDate(iso);
  }

  protected cells(run: RunSummary): Cell[] {
    return ALL_TARGETS.map((target) => {
      const p: Prediction | undefined = run.predictions.find((x) => x.target === target);
      if (!p) return { glyph: '', text: '–', tip: 'No prediction in this run', cls: 'k-insufficient' };
      const kind = kindOf(p);
      const text = kind === 'above' || kind === 'below' ? percent(p.probability)
        : kind === 'present' ? 'present' : kind === 'baseline' ? 'baseline' : 'n/a';
      return { glyph: KIND_INFO[kind].glyph, text, tip: KIND_INFO[kind].label, cls: `k-${kind}` };
    });
  }
}