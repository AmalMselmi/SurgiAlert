import { HttpErrorResponse } from '@angular/common/http';
import {
  describeError, flaggedAreas, kindOf, originOf, parseExplanation, percent, safeUrl, statusInfo,
} from './format';
import { Prediction } from './models';

const base: Prediction = {
  target: 'blood', state: 'at_risk', probability: 0.4, threshold: 0.039, above_threshold: true, model: 'm',
};

describe('result categories', () => {
  it('keeps the four kinds of result apart', () => {
    expect(kindOf(base)).toBe('above');
    expect(kindOf({ ...base, above_threshold: false })).toBe('below');
    expect(kindOf({ ...base, state: 'already_present', probability: null, above_threshold: null })).toBe('present');
    expect(kindOf({ ...base, state: 'abnormal_at_baseline', probability: null, above_threshold: null })).toBe('baseline');
    expect(kindOf({ ...base, state: 'insufficient_information', probability: null, above_threshold: null })).toBe('insufficient');
  });

  it('treats an unknown state as insufficient information, never as a prediction', () => {
    expect(kindOf({ state: 'something_new', above_threshold: null })).toBe('insufficient');
  });

  it('flags only measured criteria and predictions above the threshold', () => {
    const predictions: Prediction[] = [
      { ...base, target: 'kidney', state: 'already_present', probability: null, above_threshold: null },
      base,
      { ...base, target: 'liver', above_threshold: false },
      { ...base, target: 'glucose', state: 'abnormal_at_baseline', probability: null, above_threshold: null },
    ];
    expect(flaggedAreas(predictions)).toEqual(['Kidney', 'Blood']);
  });
});

describe('formatting', () => {
  it('formats percentages without inventing precision', () => {
    expect(percent(0.4153)).toBe('41.5%');
    expect(percent(0.00004)).toBe('<0.1%');
    expect(percent(0)).toBe('0.0%');
    expect(percent(null)).toBe('–');
  });

  it('tells synthetic demo patients from real research cases', () => {
    expect(originOf({ synthetic: true, reference: 'SYNTHETIC-001' })).toBe('synthetic');
    expect(originOf({ synthetic: false, reference: 'VITALDB-12' })).toBe('vitaldb');
    expect(originOf({ synthetic: false, reference: 'OTHER-1' })).toBe('research');
  });

  it('turns an explanation sentence into a row and keeps unknown text as it is', () => {
    expect(parseExplanation('lab_hb (value: 8.4) raises the model score')).toMatchObject({
      label: 'Hemoglobin (lab)', value: '8.4', effect: 'raises',
    });
    expect(parseExplanation('lab_ast (value: missing) lowers the model score')?.value).toBe('missing');
    expect(parseExplanation('something unexpected')).toBeNull();
  });

  it('accepts only https links', () => {
    expect(safeUrl('https://europepmc.org/article/PMC/PMC1')).toContain('europepmc');
    expect(safeUrl('javascript:alert(1)')).toBeNull();
    expect(safeUrl('http://insecure.example')).toBeNull();
  });

  it('knows every run status and shows unknown ones as they are', () => {
    expect(statusInfo('pending_review').label).toContain('awaiting human review');
    expect(statusInfo('weird').label).toBe('weird');
  });
});

describe('error messages', () => {
  it('explains an unreachable server and shows the server detail otherwise', () => {
    expect(describeError(new HttpErrorResponse({ status: 0 }))).toContain('Cannot reach the server');
    expect(describeError(new HttpErrorResponse({ status: 409, error: { detail: 'Run x is busy.' } })))
      .toBe('Run x is busy.');
    expect(describeError(new HttpErrorResponse({ status: 422, error: { detail: [{ msg: 'bad value' }] } })))
      .toBe('bad value');
    expect(describeError(new Error('boom'), 'fallback')).toBe('fallback');
  });
});