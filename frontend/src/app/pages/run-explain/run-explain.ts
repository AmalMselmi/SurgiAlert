import { Component, computed, inject } from '@angular/core';
import { TARGET_LABELS, kindOf, parseExplanation } from '../../format';
import { RunStore } from '../../services/run-store';
import { KindBadge } from '../../shared/badges';

@Component({
  selector: 'app-run-explain',
  imports: [KindBadge],
  templateUrl: './run-explain.html',
  styleUrl: './run-explain.css',
})
export class RunExplain {
  private readonly store = inject(RunStore);
  protected readonly cards = computed(() => {
    const run = this.store.run();
    return (run?.report?.findings ?? []).map((f) => {
      const prediction = run?.predictions.find((p) => p.target === f.target);
      return {
        target: f.target, label: TARGET_LABELS[f.target] ?? f.area,
        kind: prediction ? kindOf(prediction) : ('insufficient' as const),
        rows: f.model_explanation.map((line) => {
          const parsed = parseExplanation(line);
          return parsed
            ? { ...parsed, raw: line }
            : { raw: line, label: line, value: '', effect: 'raises' as const, feature: '' };
        }),
      };
    });
  });
}