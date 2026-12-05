import { Component, computed, input } from '@angular/core';
import { RouterLink } from '@angular/router';
import {
  KIND_INFO, TARGET_LABELS, TEST_NAMES, kindOf, number1, percent, timeLabel,
} from '../../format';
import { Finding, ModelInfo, Prediction } from '../../models';
import { KindBadge } from '../badges';

/** One alert area. The layout depends on the kind of result, so they cannot be confused. */
@Component({
  selector: 'app-risk-card',
  imports: [KindBadge, RouterLink],
  templateUrl: './risk-card.html',
  styleUrl: './risk-card.css',
})
export class RiskCard {
  readonly prediction = input.required<Prediction>();
  readonly finding = input<Finding | null>(null);
  readonly info = input<ModelInfo | null>(null);
  readonly checkpoint = input<number>(0);

  protected readonly kind = computed(() => kindOf(this.prediction()));
  protected readonly title = computed(() => TARGET_LABELS[this.prediction().target] ?? this.prediction().target);
  protected readonly pct = computed(() => percent(this.prediction().probability));
  protected readonly thresholdText = computed(() => percent(this.prediction().threshold));
  private readonly axisMax = computed(() => {
    const p = this.prediction();
    return Math.max(p.probability ?? 0, p.threshold) * 1.25 || 1;
  });
  protected readonly axisText = computed(() => percent(this.axisMax(), 0));
  protected readonly fill = computed(() => ((this.prediction().probability ?? 0) / this.axisMax()) * 100);
  protected readonly mark = computed(() => (this.prediction().threshold / this.axisMax()) * 100);
  protected readonly barLabel = computed(() =>
    `Model estimate ${this.pct()}, review threshold ${this.thresholdText()}. ${KIND_INFO[this.kind()].label}.`);
  protected readonly calibration = computed(() => {
    const target = this.info()?.targets[this.prediction().target];
    if (!target) return 'The estimate is not a clinical certainty.';
    return target.calibrated
      ? 'Calibrated model estimate, still not a clinical certainty.'
      : 'Uncalibrated model score, not a clinical certainty.';
  });
  protected readonly window = computed(() => {
    if (this.prediction().target === 'death_or_icu_long') {
      return 'Outcome: in-hospital death or ICU stay of 7 days or more.';
    }
    const horizon = this.info()?.alert_horizon_h ?? null;
    const end = horizon === null ? 168 : Math.min(168, this.checkpoint() + horizon);
    return `Event window: from this checkpoint until hour ${end} after surgery.`;
  });

  protected testName(test: string): string {
    return TEST_NAMES[test] ?? test;
  }
  protected number(value: number | null): string {
    return number1(value);
  }
  protected time(hours: number): string {
    return timeLabel(hours);
  }
}