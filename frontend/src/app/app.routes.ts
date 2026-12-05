import { Routes } from '@angular/router';
import { DashboardPage } from './pages/dashboard/dashboard';
import { HistoryPage } from './pages/history/history';
import { Login } from './pages/login/login';
import { PatientPage } from './pages/patient/patient';
import { PatientsPage } from './pages/patients/patients';
import { RunEvidence } from './pages/run-evidence/run-evidence';
import { RunExplain } from './pages/run-explain/run-explain';
import { RunLabs } from './pages/run-labs/run-labs';
import { RunMissing } from './pages/run-missing/run-missing';
import { RunReport } from './pages/run-report/run-report';
import { RunRisks } from './pages/run-risks/run-risks';
import { RunShell } from './pages/run-shell/run-shell';
import { RunTrace } from './pages/run-trace/run-trace';
import { requireLogin } from './services/guards';

export const routes: Routes = [
  { path: 'login', component: Login, title: 'Log in · SurgiAlert' },
  {
    path: '',
    canActivate: [requireLogin],
    children: [
      { path: '', pathMatch: 'full', redirectTo: 'dashboard' },
      { path: 'dashboard', component: DashboardPage, title: 'Dashboard · SurgiAlert' },
      { path: 'patients', component: PatientsPage, title: 'Patients · SurgiAlert' },
      { path: 'patients/:id', component: PatientPage, title: 'Patient monitoring · SurgiAlert' },
      { path: 'patients/:id/history', component: HistoryPage, title: 'Prediction history · SurgiAlert' },
      {
        path: 'runs/:runId',
        component: RunShell,
        children: [
          { path: '', pathMatch: 'full', redirectTo: 'risks' },
          { path: 'risks', component: RunRisks, title: 'Risk indicators · SurgiAlert' },
          { path: 'labs', component: RunLabs, title: 'Laboratory trends · SurgiAlert' },
          { path: 'missing', component: RunMissing, title: 'Missing information · SurgiAlert' },
          { path: 'explanations', component: RunExplain, title: 'Model explanations · SurgiAlert' },
          { path: 'evidence', component: RunEvidence, title: 'Medical evidence · SurgiAlert' },
          { path: 'report', component: RunReport, title: 'Report and review · SurgiAlert' },
          { path: 'trace', component: RunTrace, title: 'Agent trace · SurgiAlert' },
        ],
      },
    ],
  },
  { path: '**', redirectTo: '' },
];