import { Component } from '@angular/core';
import { KIND_INFO, Kind } from '../../format';
import { KindBadge } from '../badges';

@Component({
  selector: 'app-legend',
  imports: [KindBadge],
  templateUrl: './legend.html',
  styleUrl: './legend.css',
})
export class Legend {
  protected readonly kinds: Kind[] = ['above', 'below', 'present', 'baseline', 'insufficient'];
  protected meaning(kind: Kind): string {
    return KIND_INFO[kind].meaning;
  }
}