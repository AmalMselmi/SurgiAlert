import { Component, computed, input } from '@angular/core';
import { TEST_NAMES, TEST_UNITS, number1 } from '../../format';
import { LabResult } from '../../models';
import { isAvailable } from '../timeline-chart/timeline-chart';

const W = 380;
const H = 180;
const PAD = { left: 44, right: 12, top: 14, bottom: 36 };

interface Point { x: number; y: number; available: boolean; tip: string; clamped: boolean }

/** Trend of one laboratory test around the checkpoint. */
@Component({
  selector: 'app-lab-chart',
  templateUrl: './lab-chart.html',
  styleUrl: './lab-chart.css',
})
export class LabChart {
  readonly test = input.required<string>();
  readonly labs = input.required<LabResult[]>();
  readonly checkpoint = input.required<number>();
  readonly turnaroundMin = input<number>(60);

  protected readonly w = W;
  protected readonly h = H;
  protected readonly pad = PAD;
  protected readonly name = computed(() => TEST_NAMES[this.test()] ?? this.test());
  protected readonly unit = computed(() => TEST_UNITS[this.test()] ?? '');

  protected readonly geometry = computed(() => {
    const labs = this.labs();
    const cp = this.checkpoint();
    const times = labs.map((l) => l.time_h);
    const lo = Math.max(-72, Math.min(-12, ...times));
    const later = times.filter((t) => t <= 168);
    const hi = Math.min(168, Math.max(cp, ...later) + 6);
    const values = labs.map((l) => l.result);
    const min = Math.min(...values);
    const max = Math.max(...values);
    const pad = (max - min) * 0.15 || Math.abs(max) * 0.1 || 1;
    const yLo = min - pad;
    const yHi = max + pad;
    const x = (t: number) => PAD.left + ((Math.max(t, lo) - lo) / (hi - lo)) * (W - PAD.left - PAD.right);
    const y = (v: number) => PAD.top + (1 - (v - yLo) / (yHi - yLo)) * (H - PAD.top - PAD.bottom);

    const points: Point[] = [...labs].sort((a, b) => a.time_h - b.time_h).map((l) => ({
      x: x(l.time_h), y: y(l.result), clamped: l.time_h < lo,
      available: isAvailable(l.time_h, cp, this.turnaroundMin()),
      tip: `${number1(l.result)} at ${number1(l.time_h)} h`
        + (isAvailable(l.time_h, cp, this.turnaroundMin()) ? '' : ' (not available at this checkpoint)'),
    }));
    const used = points.filter((p) => p.available);
    const path = used.length > 1 ? used.map((p, i) => `${i ? 'L' : 'M'}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ') : '';
    const xTicks = [-48, -24, 0, 24, 48, 72, 96, 120, 144, 168]
      .filter((t) => t >= lo && t <= hi).map((t) => ({ value: t, x: x(t) }));
    const yTicks = [yLo + pad * 0.5, (yLo + yHi) / 2, yHi - pad * 0.5]
      .map((v) => ({ value: v, y: y(v), label: String(Number(v.toPrecision(3))) }));
    return {
      points, path, xTicks, yTicks, cpX: x(cp), clamped: points.filter((p) => p.clamped).length,
      surgeryX: lo < 0 ? x(0) : null,
    };
  });
}