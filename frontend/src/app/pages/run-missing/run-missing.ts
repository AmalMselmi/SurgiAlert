import { Component, computed, inject } from '@angular/core';
import { KIND_INFO, TARGET_LABELS, TEST_NAMES, kindOf } from '../../format';
import { RunStore } from '../../services/run-store';
import { KindBadge } from '../../shared/badges';

@Component({
  selector: 'app-run-missing',
  imports: [KindBadge],
  templateUrl: './run-missing.html',
  styleUrl: './run-missing.css',
})
export class RunMissing {
  protected readonly store = inject(RunStore);
  protected readonly notPredicted = computed(() =>
    (this.store.run()?.predictions ?? []).map((p) => ({ p, kind: kindOf(p) }))
      .filter((x) => x.kind === 'baseline' || x.kind === 'insufficient')
      .map((x) => ({
        target: x.p.target, kind: x.kind, label: TARGET_LABELS[x.p.target] ?? x.p.target,
        meaning: KIND_INFO[x.kind].meaning,
      })));
  protected readonly tests = computed(() =>
    (this.store.run()?.report?.missing_information.lab_tests_without_result ?? [])
      .map((code) => ({ code, name: TEST_NAMES[code] ?? code })));
}