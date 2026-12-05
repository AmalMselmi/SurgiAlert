import { Component, computed, inject } from '@angular/core';
import { LAB_GROUPS } from '../../format';
import { LabResult } from '../../models';
import { RunStore } from '../../services/run-store';
import { LabChart } from '../../shared/lab-chart/lab-chart';

@Component({
  selector: 'app-run-labs',
  imports: [LabChart],
  templateUrl: './run-labs.html',
})
export class RunLabs {
  protected readonly store = inject(RunStore);
  protected readonly checkpoint = computed(() => this.store.run()?.checkpoint_h ?? 0);
  protected readonly groups = computed(() => {
    const labs = this.store.patient()?.labs ?? [];
    const byTest = new Map<string, LabResult[]>();
    for (const lab of labs) byTest.set(lab.name, [...(byTest.get(lab.name) ?? []), lab]);
    return LAB_GROUPS.map((g) => ({
      title: g.title,
      tests: g.tests.filter((t) => byTest.has(t)).map((t) => ({ test: t, labs: byTest.get(t)! })),
    })).filter((g) => g.tests.length > 0);
  });
}