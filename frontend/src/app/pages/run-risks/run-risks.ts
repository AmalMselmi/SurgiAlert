import { Component, computed, inject } from '@angular/core';
import { ALERT_TARGETS, OVERALL_TARGET } from '../../format';
import { Prediction } from '../../models';
import { RunStore } from '../../services/run-store';
import { Legend } from '../../shared/legend/legend';
import { RiskCard } from '../../shared/risk-card/risk-card';

@Component({
  selector: 'app-run-risks',
  imports: [RiskCard, Legend],
  templateUrl: './run-risks.html',
})
export class RunRisks {
  protected readonly store = inject(RunStore);
  private readonly predictions = computed(() => this.store.run()?.predictions ?? []);
  protected readonly checkpoint = computed(() => this.store.run()?.checkpoint_h ?? 0);
  protected readonly alerts = computed(() =>
    ALERT_TARGETS.map((t) => this.predictions().find((p) => p.target === t)).filter((p): p is Prediction => !!p));
  protected readonly overall = computed(() => this.predictions().find((p) => p.target === OVERALL_TARGET));

  protected finding(target: string) {
    return this.store.run()?.report?.findings.find((f) => f.target === target) ?? null;
  }
}