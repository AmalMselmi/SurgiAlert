import { TestBed } from '@angular/core/testing';
import { LabResult, RunSummary } from '../../models';
import { TimelineChart, isAvailable, timeToX } from '../timeline-chart/timeline-chart';

describe('laboratory availability', () => {
  it('uses a result only when specimen time plus delay is not after the checkpoint', () => {
    expect(isAvailable(23, 24, 60)).toBe(true);
    expect(isAvailable(23.5, 24, 60)).toBe(false);
    expect(isAvailable(30, 24, 60)).toBe(false);
  });

  it('places later times further right', () => {
    expect(timeToX(0)).toBeLessThan(timeToX(24));
    expect(timeToX(24)).toBeLessThan(timeToX(72));
  });
});

describe('TimelineChart', () => {
  const labs: LabResult[] = [
    { name: 'hb', result: 11, time_h: -24 }, { name: 'hb', result: 8.4, time_h: 20 },
    { name: 'cr', result: 1.4, time_h: 20 }, { name: 'hb', result: 7.6, time_h: 30 },
  ];
  const run = (id: string, cp: number, status = 'pending_review'): RunSummary => ({
    id, patient_id: 1, checkpoint_h: cp, use_llm: false, status, errors: [], model_version: 'm',
    created_at: '2026-01-01T00:00:00Z', finished_at: null, newer_data_available: false,
    predictions: [{ target: 'blood', state: 'at_risk', probability: 0.4, threshold: 0.1, above_threshold: true, model: 'm' }],
  });

  function render(checkpoint: number, runs: RunSummary[] = []): HTMLElement {
    const fixture = TestBed.createComponent(TimelineChart);
    fixture.componentRef.setInput('labs', labs);
    fixture.componentRef.setInput('runs', runs);
    fixture.componentRef.setInput('checkpoint', checkpoint);
    fixture.detectChanges();
    return fixture.nativeElement as HTMLElement;
  }

  it('draws results after the checkpoint hollow, so they are never shown as used', () => {
    const el = render(24);
    expect(el.querySelectorAll('circle.lab').length).toBe(2); // hb 20 h, cr 20 h
    expect(el.querySelectorAll('circle.lab-later').length).toBe(1); // hb 30 h
    expect(el.textContent).toContain('not available at this checkpoint');
  });

  it('moves results into the available group as the checkpoint advances', () => {
    expect(render(36).querySelectorAll('circle.lab-later').length).toBe(0);
  });

  it('reports pre-operative results as not drawn and shows one bubble per checkpoint', () => {
    const el = render(24, [run('a', 24), run('b', 24), run('c', 48, 'failed')]);
    expect(el.textContent).toContain('1 result(s) before surgery or after 72 h are not drawn');
    expect(el.querySelectorAll('g.bubble').length).toBe(2);
    expect(el.querySelector('g.bubble.bad')).not.toBeNull();
  });
});