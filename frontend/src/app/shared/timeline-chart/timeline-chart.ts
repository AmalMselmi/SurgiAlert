import { Component, computed, input, output } from '@angular/core';
import {
  ALERT_TARGETS, AREA_TESTS, CHECKPOINTS, TARGET_LABELS, TEST_NAMES, flaggedAreas, number1,
} from '../../format';
import { LabResult, RunSummary } from '../../models';

const W = 780;
const LEFT = 130;
const RIGHT = 20;
const RUN_Y = 46;
const LANES_Y = 96;
const LANE_H = 38;
const HORIZON_H = 72;

interface Dot { x: number; y: number; available: boolean; tip: string }
interface Bubble { x: number; cp: number; cls: string; text: string; tip: string; runId: string }

/** x position of a time (hours after the end of surgery) on the 72-hour axis. */
export function timeToX(hours: number): number {
  return LEFT + (hours / HORIZON_H) * (W - LEFT - RIGHT);
}

export function isAvailable(labTimeH: number, checkpointH: number, turnaroundMin: number): boolean {
  return labTimeH + turnaroundMin / 60 <= checkpointH;
}

@Component({
  selector: 'app-timeline-chart',
  templateUrl: './timeline-chart.html',
  styleUrl: './timeline-chart.css',
})
export class TimelineChart {
  readonly labs = input<LabResult[]>([]);
  readonly runs = input<RunSummary[]>([]);
  readonly checkpoint = input<number>(24);
  readonly turnaroundMin = input<number>(60);
  readonly open = output<string>();

  protected readonly width = W;
  protected readonly runY = RUN_Y;
  protected readonly laneH = LANE_H;
  protected readonly lanesTop = LANES_Y - 19;
  protected readonly lanesHeight = ALERT_TARGETS.length * LANE_H;
  protected readonly axisY = LANES_Y - 19 + ALERT_TARGETS.length * LANE_H + 6;
  protected readonly height = this.axisY + 42;
  protected readonly endX = timeToX(HORIZON_H);
  protected readonly ticks = [0, 12, 24, 36, 48, 60, 72];
  protected readonly lanes = ALERT_TARGETS.map((area, i) => ({
    area, label: TARGET_LABELS[area], y: LANES_Y + i * LANE_H,
    tests: AREA_TESTS[area].join(', '),
  }));

  protected readonly cpX = computed(() => timeToX(this.checkpoint()));

  protected readonly dots = computed<Dot[]>(() => {
    const out: Dot[] = [];
    for (const lane of this.lanes) {
      const tests = AREA_TESTS[lane.area];
      tests.forEach((test, index) => {
        const y = lane.y + (index - (tests.length - 1) / 2) * 11 - 2;
        for (const lab of this.labs()) {
          if (lab.name !== test || lab.time_h < 0 || lab.time_h > HORIZON_H) continue;
          out.push({
            x: timeToX(lab.time_h), y,
            available: isAvailable(lab.time_h, this.checkpoint(), this.turnaroundMin()),
            tip: `${TEST_NAMES[test] ?? test} ${number1(lab.result)} at ${number1(lab.time_h)} h`,
          });
        }
      });
    }
    return out;
  });

  protected readonly hidden = computed(() => {
    const shown = new Set(Object.values(AREA_TESTS).flat());
    return this.labs().filter((l) => shown.has(l.name) && (l.time_h < 0 || l.time_h > HORIZON_H)).length;
  });

  protected readonly bubbles = computed<Bubble[]>(() => {
    const out: Bubble[] = [];
    for (const cp of CHECKPOINTS) {
      const atCheckpoint = this.runs().filter((r) => r.checkpoint_h === cp);
      const latest = atCheckpoint[0]; // the API lists the newest run first
      if (!latest) continue;
      const flagged = flaggedAreas(latest.predictions).length;
      const failed = ['failed', 'blocked', 'invalid_data'].includes(latest.status);
      const waiting = ['queued', 'running'].includes(latest.status);
      out.push({
        x: timeToX(cp), cp, runId: latest.id,
        cls: failed ? 'bad' : waiting ? 'wait' : flagged > 0 ? 'flag' : 'clear',
        text: failed ? '!' : waiting ? '…' : String(flagged),
        tip: `Run at ${cp} h: ${latest.status.replace('_', ' ')}, ${flagged} area(s) flagged`
          + (atCheckpoint.length > 1 ? ` (${atCheckpoint.length - 1} older run(s))` : ''),
      });
    }
    return out;
  });

  protected x(hours: number): number {
    return timeToX(hours);
  }
}