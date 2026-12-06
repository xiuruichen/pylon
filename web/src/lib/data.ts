import { z } from 'zod'

const nullableNum = z.number().nullable()

const Band = z.record(z.string(), nullableNum)

export const PlayerSchema = z.object({
  id: z.string(),
  name: z.string(),
  team: z.string(),
  opp: z.string().nullable().optional(),
  pos: z.string(),
  p_active: z.number(),
  status: z.string().nullable().optional(),
  sim_if_plays: z.number(),
  q50: z.number(),
  hist: z.array(z.number()),
  hist_max: z.number(),
  ecr_rank: nullableNum,
  ecr_pts: nullableNum,
  stack: z.number(),
  expected: z.number(),
  band: Band,
})
export type Player = z.infer<typeof PlayerSchema>

export const GameSchema = z.object({
  home: z.string(),
  away: z.string(),
  spread: z.number(),
  total: z.number(),
  pts_home: z.number(),
  pts_away: z.number(),
})
export type Game = z.infer<typeof GameSchema>

export const ForecastSchema = z.object({
  season: z.number(),
  week: z.number(),
  model_version: z.string(),
  replay: z.boolean().optional(),
  git_sha: z.string().optional(),
  games: z.array(GameSchema),
  players: z.array(PlayerSchema),
})
export type Forecast = z.infer<typeof ForecastSchema>

export const IndexSchema = z.object({
  forecasts: z.array(
    z.object({ file: z.string(), season: z.number(), week: z.number(), model_version: z.string(), replay: z.boolean(), sha256: z.string() }),
  ),
})
export type DataIndex = z.infer<typeof IndexSchema>

const BASE = (import.meta.env.VITE_DATA_URL as string | undefined) ?? '/data'

async function getJson(path: string): Promise<unknown> {
  const r = await fetch(`${BASE}/${path}`)
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`)
  return r.json()
}

export const loadIndex = async (): Promise<DataIndex> => IndexSchema.parse(await getJson('index.json'))
export const loadForecast = async (file: string): Promise<Forecast> => ForecastSchema.parse(await getJson(file))

/** Unique key: a player traded inside the roster window can legitimately appear once per team (e.g. an id on two teams). */
export const uid = (p: Pick<Player, 'id' | 'team'>) => `${p.id}|${p.team}`

/** The game a player's team is in, with the favourite and line as a human string. */
export function gameFor(f: Forecast, team: string): { text: string; game: Game } | null {
  const g = f.games.find((x) => x.home === team || x.away === team)
  if (!g) return null
  const fav = g.spread > 0 ? g.home : g.away
  return { game: g, text: `${g.away} @ ${g.home} · ${fav} -${Math.abs(g.spread)} · O/U ${g.total}` }
}
