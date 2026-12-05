import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { TestBed } from '@angular/core/testing';
import { provideRouter } from '@angular/router';
import { API_URL } from '../config';
import { AuthService } from './auth.service';

describe('AuthService', () => {
  let http: HttpTestingController;

  function setup(): AuthService {
    TestBed.configureTestingModule({
      providers: [provideRouter([]), provideHttpClient(), provideHttpClientTesting()],
    });
    http = TestBed.inject(HttpTestingController);
    return TestBed.inject(AuthService);
  }

  beforeEach(() => sessionStorage.clear());

  it('logs in, remembers the session in this tab and exposes the role', () => {
    const auth = setup();
    auth.login('amal', 'secret-password').subscribe();
    const call = http.expectOne(`${API_URL}/auth/login`);
    expect(call.request.body).toEqual({ username: 'amal', password: 'secret-password' });
    call.flush({ access_token: 'tok', token_type: 'bearer', username: 'amal', role: 'clinician' });
    expect(auth.loggedIn()).toBe(true);
    expect(auth.isClinician()).toBe(true);
    expect(sessionStorage.getItem('surgialert.session')).toContain('tok');
    expect(localStorage.getItem('surgialert.session')).toBeNull();
  });

  it('stays logged out after a refused login and keeps no password', () => {
    const auth = setup();
    auth.login('amal', 'wrong').subscribe({ error: () => undefined });
    http.expectOne(`${API_URL}/auth/login`).flush({ detail: 'Wrong' }, { status: 401, statusText: 'x' });
    expect(auth.loggedIn()).toBe(false);
    expect(sessionStorage.getItem('surgialert.session')).toBeNull();
  });

  it('restores a saved session and ignores damaged storage', () => {
    sessionStorage.setItem('surgialert.session', JSON.stringify({ token: 't', username: 'u', role: 'viewer' }));
    expect(setup().isClinician()).toBe(false);
    TestBed.resetTestingModule();
    sessionStorage.setItem('surgialert.session', '{not json');
    expect(setup().loggedIn()).toBe(false);
  });
});