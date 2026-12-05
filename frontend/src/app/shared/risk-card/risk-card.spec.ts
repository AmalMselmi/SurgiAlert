import { TestBed } from '@angular/core/testing';
import { provideRouter } from '@angular/router';
import { Prediction } from '../../models';
import { RiskCard } from './risk-card';

function render(prediction: Prediction): HTMLElement {
  TestBed.configureTestingModule({ providers: [provideRouter([])] });
  const fixture = TestBed.createComponent(RiskCard);
  fixture.componentRef.setInput('prediction', prediction);
  fixture.componentRef.setInput('checkpoint', 24);
  fixture.detectChanges();
  return fixture.nativeElement as HTMLElement;
}

const base: Prediction = {
  target: 'blood', state: 'at_risk', probability: 0.415, threshold: 0.039, above_threshold: true, model: 'm',
};

describe('RiskCard keeps the four kinds of result visibly different', () => {
  it('shows a model estimate with its threshold, labelled as not a certainty', () => {
    const el = render(base);
    expect(el.textContent).toContain('41.5%');
    expect(el.textContent).toContain('model estimate');
    expect(el.textContent).toContain('review threshold 3.9%');
    expect(el.textContent).toContain('not a clinical certainty');
    expect(el.textContent).toContain('Predicted risk above review threshold');
    expect(el.querySelector('.bar')).not.toBeNull();
  });

  it('says "below threshold" without saying "no risk"', () => {
    const el = render({ ...base, probability: 0.01, above_threshold: false });
    expect(el.textContent).toContain('below review threshold');
    expect(el.textContent?.toLowerCase()).not.toContain('no risk');
    expect(el.textContent?.toLowerCase()).not.toContain('safe');
  });

  it('shows a measured, already-present abnormality without any probability', () => {
    const el = render({ ...base, state: 'already_present', probability: null, above_threshold: null });
    expect(el.textContent).toContain('Already present (measured)');
    expect(el.textContent).toContain('Measured, not predicted');
    expect(el.textContent).not.toContain('%');
    expect(el.querySelector('.bar')).toBeNull();
  });

  it('shows a baseline abnormality as not predicted', () => {
    const el = render({ ...base, state: 'abnormal_at_baseline', probability: null, above_threshold: null });
    expect(el.textContent).toContain('Abnormal before surgery (not predicted)');
    expect(el.textContent).toContain('No prediction is made');
    expect(el.querySelector('.bar')).toBeNull();
  });

  it('shows missing information as not predicted, never as a low number', () => {
    const el = render({ ...base, state: 'insufficient_information', probability: null, above_threshold: null });
    expect(el.textContent).toContain('Not enough information (not predicted)');
    expect(el.textContent).toContain('Some information is missing');
    expect(el.textContent).not.toContain('%');
  });
});