import { Component, computed, input } from '@angular/core';
import { KIND_INFO, Kind, ORIGIN_INFO, Origin, statusInfo } from '../format';

/** The result category. Shape and text differ, so colour is never the only signal. */
@Component({
  selector: 'app-kind-badge',
  template: `<span class="badge" [class]="'k-' + kind()"><span aria-hidden="true">{{ glyph() }}</span>
    {{ label() }}</span>`,
})
export class KindBadge {
  readonly kind = input.required<Kind>();
  protected readonly glyph = computed(() => KIND_INFO[this.kind()].glyph);
  protected readonly label = computed(() => KIND_INFO[this.kind()].label);
}

@Component({
  selector: 'app-origin-badge',
  template: `<span class="badge" [class]="'o-' + origin()" [title]="note()">{{ label() }}</span>`,
})
export class OriginBadge {
  readonly origin = input.required<Origin>();
  protected readonly label = computed(() => ORIGIN_INFO[this.origin()].label);
  protected readonly note = computed(() => ORIGIN_INFO[this.origin()].note);
}

@Component({
  selector: 'app-status-badge',
  template: `<span class="badge" [class]="'s-' + info().tone">{{ info().label }}</span>`,
})
export class StatusBadge {
  readonly status = input.required<string>();
  protected readonly info = computed(() => statusInfo(this.status()));
}