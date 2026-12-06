// Helpers over the fourth-down value table. q[a][b] = expected net points of [go, field goal, punt] with a+1 yards to go and b+1 yards
// to the end zone; null where a choice does not exist (a field goal from beyond range).
export const ACTIONS = ['Go for it', 'Field goal', 'Punt'] as const
export const ACTION_COLOR = ['#2ee6c2', '#ffc857', '#8b7bff']

export const bestAction = (q: (number | null)[]): number => {
  let b = 0
  let bv = -Infinity
  q.forEach((v, i) => {
    if (v != null && v > bv) {
      bv = v
      b = i
    }
  })
  return b
}
export const bestValue = (q: (number | null)[]): number => {
  const v = q[bestAction(q)]
  return v ?? 0
}

/** "own 45" or "opp 38" from yards to the opponent end zone. */
export const fieldLabel = (yl: number) => (yl > 50 ? `own ${100 - yl}` : `opp ${yl}`)
