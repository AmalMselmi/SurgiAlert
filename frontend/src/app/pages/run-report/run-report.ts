import { Component, computed, inject, signal } from '@angular/core';
import {
  ANSWER_ORIGIN, TARGET_LABELS, TEST_NAMES, describeError, formatDate, kindOf, number1, percent,
} from '../../format';
import { Answer } from '../../models';
import { ApiService } from '../../services/api.service';
import { AuthService } from '../../services/auth.service';
import { RunStore } from '../../services/run-store';
import { KindBadge } from '../../shared/badges';

@Component({
  selector: 'app-run-report',
  imports: [KindBadge],
  templateUrl: './run-report.html',
  styleUrl: './run-report.css',
})
export class RunReport {
  protected readonly auth = inject(AuthService);
  private readonly api = inject(ApiService);
  private readonly store = inject(RunStore);
  protected readonly run = this.store.run;
  protected readonly report = computed(() => this.store.run()?.report ?? null);
  protected readonly review = computed(() => this.store.run()?.review ?? null);
  protected readonly decisions = [
    { value: 'approve', label: 'Approve this draft' },
    { value: 'needs_changes', label: 'Needs changes' },
    { value: 'reject', label: 'Reject this draft' },
  ];
  protected readonly decision = signal('');
  protected readonly comment = signal('');
  protected readonly saving = signal(false);
  protected readonly reviewError = signal<string | null>(null);
  protected readonly question = signal('');
  protected readonly asking = signal(false);
  protected readonly askError = signal<string | null>(null);
  protected readonly answers = signal<(Answer & { question: string })[]>([]);

  protected readonly rows = computed(() => {
    const run = this.store.run();
    return (run?.report?.findings ?? []).map((f) => {
      const p = run?.predictions.find((x) => x.target === f.target);
      const kind = p ? kindOf(p) : 'insufficient';
      return {
        target: f.target, label: TARGET_LABELS[f.target] ?? f.area, kind,
        estimate: kind === 'above' || kind === 'below'
          ? `${percent(f.probability)} (threshold ${percent(f.threshold)})` : 'not predicted',
        measured: f.measured.map((m) =>
          `${TEST_NAMES[m.test] ?? m.test} ${number1(m.latest)} (before surgery ${number1(m.baseline_lab)})`)
          .join('; ') || '–',
      };
    });
  });

  protected decisionText(decision: string): string {
    return this.decisions.find((d) => d.value === decision)?.label ?? decision;
  }
  protected date(iso: string): string {
    return formatDate(iso);
  }
  protected origin(origin: string): string {
    return ANSWER_ORIGIN[origin] ?? origin;
  }
  protected print(): void {
    window.print();
  }

  protected submit(): void {
    const run = this.store.run();
    if (!run || !this.decision()) return;
    this.saving.set(true);
    this.reviewError.set(null);
    this.api.review(run.id, this.decision(), this.comment().trim()).subscribe({
      next: (updated) => { this.store.setRun(updated); this.saving.set(false); },
      error: (error: unknown) => {
        this.saving.set(false);
        this.reviewError.set(describeError(error, 'The decision could not be saved.'));
      },
    });
  }

  protected ask(event: Event): void {
    event.preventDefault();
    const run = this.store.run();
    const question = this.question().trim();
    if (!run || !question) return;
    this.asking.set(true);
    this.askError.set(null);
    this.api.ask(run.id, question).subscribe({
      next: (answer) => {
        this.answers.update((list) => [{ ...answer, question }, ...list]);
        this.question.set('');
        this.asking.set(false);
      },
      error: (error: unknown) => {
        this.asking.set(false);
        this.askError.set(describeError(error, 'The question could not be answered.'));
      },
    });
  }
}