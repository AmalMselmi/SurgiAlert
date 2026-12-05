import { Component, computed, inject, signal } from '@angular/core';
import { RouterLink } from '@angular/router';
import { describeError, formatDate, originOf } from '../../format';
import { Patient } from '../../models';
import { ApiService } from '../../services/api.service';
import { OriginBadge } from '../../shared/badges';

@Component({
  selector: 'app-patients',
  imports: [RouterLink, OriginBadge],
  templateUrl: './patients.html',
})
export class PatientsPage {
  private readonly api = inject(ApiService);
  protected readonly all = signal<Patient[]>([]);
  protected readonly loaded = signal(false);
  protected readonly error = signal<string | null>(null);
  protected readonly query = signal('');
  protected readonly shown = computed(() => {
    const q = this.query().trim().toLowerCase();
    return this.all().filter((p) => p.reference.toLowerCase().includes(q));
  });

  constructor() {
    this.api.patients().subscribe({
      next: (patients) => { this.all.set(patients); this.loaded.set(true); },
      error: (error: unknown) => this.error.set(describeError(error, 'The patients could not be loaded.')),
    });
  }

  protected origin = originOf;
  protected date(iso: string): string {
    return formatDate(iso);
  }
}