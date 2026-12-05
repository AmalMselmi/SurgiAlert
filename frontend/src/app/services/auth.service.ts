import { HttpClient } from '@angular/common/http';
import { Injectable, computed, inject, signal } from '@angular/core';
import { Router } from '@angular/router';
import { Observable, map } from 'rxjs';
import { API_URL } from '../config';
import { LoginResponse, Session } from '../models';

const KEY = 'surgialert.session';

function readSession(): Session | null {
  try {
    const raw = sessionStorage.getItem(KEY);
    const data = raw ? (JSON.parse(raw) as Partial<Session>) : null;
    return data?.token && data.username && data.role ? (data as Session) : null;
  } catch {
    return null; // storage blocked or damaged: simply not logged in
  }
}

/** Keeps the login token in sessionStorage (it disappears when the tab is closed). */
@Injectable({ providedIn: 'root' })
export class AuthService {
  private readonly http = inject(HttpClient);
  private readonly router = inject(Router);
  private readonly state = signal<Session | null>(readSession());

  readonly session = this.state.asReadonly();
  readonly loggedIn = computed(() => this.state() !== null);
  readonly isClinician = computed(() => this.state()?.role === 'clinician');

  token(): string | null {
    return this.state()?.token ?? null;
  }

  login(username: string, password: string): Observable<Session> {
    return this.http.post<LoginResponse>(`${API_URL}/auth/login`, { username, password }).pipe(
      map((reply) => {
        const session: Session = {
          token: reply.access_token, username: reply.username, role: reply.role,
        };
        try {
          sessionStorage.setItem(KEY, JSON.stringify(session));
        } catch {
          /* the session still works until the page is reloaded */
        }
        this.state.set(session);
        return session;
      }),
    );
  }

  /** Forget the session in this browser (used when the server says 401). */
  clear(): void {
    try {
      sessionStorage.removeItem(KEY);
    } catch {
      /* nothing to remove */
    }
    this.state.set(null);
  }

  logout(): void {
    const done = () => {
      this.clear();
      void this.router.navigate(['/login']);
    };
    if (!this.token()) return done();
    this.http.post(`${API_URL}/auth/logout`, {}).subscribe({ next: done, error: done });
  }
}