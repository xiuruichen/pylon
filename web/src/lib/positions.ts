// One place for position identity. Adding a position (TE shipped with model v3) is a one-line change here.
export const POSITIONS = ['QB', 'RB', 'WR', 'TE'] as const
export type Position = (typeof POSITIONS)[number]

export const POSITION_COLOR: Record<Position, string> = {
  QB: '#ff7ac6',
  RB: '#2ee6c2',
  WR: '#4aa8ff',
  TE: '#ffc857',
}

export const isPosition = (p: string): p is Position => (POSITIONS as readonly string[]).includes(p)
