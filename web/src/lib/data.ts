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
  has: z.array(z.string()).optional(),
})
export type DataIndex = z.infer<typeof IndexSchema>

// Relative by default so the same build works at / (dev) and at /pylon/ (GitHub Pages project site).
const BASE = (import.meta.env.VITE_DATA_URL as string | undefined) ?? './data'

async function getJson(path: string): Promise<unknown> {
  const r = await fetch(`${BASE}/${path}`)
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`)
  return r.json()
}

export const loadIndex = async (): Promise<DataIndex> => IndexSchema.parse(await getJson('index.json'))
export const loadForecast = async (file: string): Promise<Forecast> => ForecastSchema.parse(await getJson(file))

// ---- track record -------------------------------------------------------------------------------------------------------
const CI = z.tuple([z.number(), z.number(), z.number()])
export const RecordSchema = z.object({
  replay: z.array(
    z.object({
      season: z.number(), weeks: z.string(), rows: z.number(), stack: z.number(), consensus: z.number(), sim: z.number(), diff: CI,
      cov90: z.number(), uncond_stack: z.number(), uncond_consensus: z.number(), weeks_won: z.number(), weeks_scored: z.number(),
    }),
  ),
  ladder: z.array(z.object({ name: z.string(), mae: z.number(), rmse: z.number(), spearman: z.number() })),
  ladder_note: z.string(),
  stack_vs_ecr: CI,
  locked: z.object({ seasons: z.string(), sim_mae: z.number(), ecr_mae: z.number(), diff: CI }),
  bands: z.object({ conf: z.tuple([z.number(), z.number(), z.number(), z.number()]), raw50: z.number(), raw90: z.number() }),
  p_active: z.object({ auc: z.number(), auc_rate: z.number() }),
  p_active_calibration: z.object({
    model: z.array(z.object({ pred: z.number(), obs: z.number(), n: z.number() })),
    rate: z.array(z.object({ pred: z.number(), obs: z.number(), n: z.number() })),
  }),
  coverage_by_position_90: z.record(z.string(), z.number()),
  prospects: z.object({ m1: z.number(), m3: z.number(), delta: CI }),
  live: z.array(
    z.object({
      season: z.number(), week: z.number(), model: z.string(), generated_at: z.string(), sha256: z.string(),
      scored: z.object({ stack: z.number(), consensus: z.number() }).nullable(),
    }),
  ),
})
export type RecordData = z.infer<typeof RecordSchema>

// ---- games --------------------------------------------------------------------------------------------------------------
const GameModel = z.object({ p_home: z.number(), mu_margin: z.number(), sd_margin: z.number(), mu_total: z.number(), sd_total: z.number() })
const EvalBlock = z.object({
  seasons: z.array(z.number()),
  n_games: z.number(),
  models: z.record(z.string(), z.object({ logloss: z.number(), margin_crps: z.number(), vs_vegas: z.tuple([z.number(), z.number(), z.number()]).nullable() })),
})
export const GamesSchema = z.object({
  forecast: z.object({
    season: z.number(), week: z.number(), model_version: z.string().optional(), generated_at: z.string().optional(),
    games: z.array(
      z.object({
        game_id: z.string(), home: z.string(), away: z.string(), gameday: z.string(), gametime_et: z.string().nullable().optional(),
        spread_line: z.number().nullable().optional(), total_line: z.number().nullable().optional(), models: z.record(z.string(), GameModel),
      }),
    ),
  }),
  eval: z.object({ dev: EvalBlock.optional(), locked: EvalBlock.optional() }),
  sha256: z.string(),
  ratings: z
    .object({
      season: z.number(), week: z.number(), league_points: z.number(),
      teams: z.record(z.string(), z.object({ off: z.number(), off_sd: z.number(), def: z.number(), def_sd: z.number() })),
      games: z.array(z.object({ home: z.string(), away: z.string(), mu_home: z.number(), mu_away: z.number(), sd_margin: z.number() })),
    })
    .nullable(),
})
export type GamesData = z.infer<typeof GamesSchema>

// ---- decisions (fourth-down value tables) --------------------------------------------------------------------------------
export const DecisionsSchema = z.object({
  actions: z.array(z.string()),
  ytg: z.array(z.number()),
  yl: z.array(z.number()),
  q: z.array(z.array(z.array(z.number().nullable()))), // [ytg][yl][action] expected points; null = choice unavailable
  kickoff_value: z.number(),
  fitted_through: z.number(),
})
export type Decisions = z.infer<typeof DecisionsSchema>

// ---- drives -------------------------------------------------------------------------------------------------------------
const Offense = z.object({
  team: z.string(), opp: z.string(), pass_rate: z.number(), outcomes: z.record(z.string(), z.number()),
  pts_per_drive: z.number(), plays_per_drive: z.number(), yards_per_drive: z.number(), drives_per_game: z.number(), target_pts: z.number(),
})
export const DrivesSchema = z.record(
  z.string(),
  z.object({ season: z.number(), week: z.number(), fit_through: z.number(), n_drives: z.number(), offenses: z.record(z.string(), Offense), notes: z.array(z.string()) }),
)
export type Drives = z.infer<typeof DrivesSchema>

// ---- prospects ----------------------------------------------------------------------------------------------------------
export const ProspectSchema = z.object({
  name: z.string(), cls: z.number(), pos: z.string(), pick: z.number(), y1: z.number().nullable(), y2: z.number().nullable(), x: z.number(), y: z.number(),
  comps: z.array(z.object({ name: z.string(), cls: z.number(), pick: z.number(), y1: z.number().nullable(), y2: z.number().nullable(), dist: z.number() })).optional(),
})
export type Prospect = z.infer<typeof ProspectSchema>

export const loadRecord = async () => RecordSchema.parse(await getJson('record.json'))
export const loadGames = async () => GamesSchema.parse(await getJson('games.json'))
export const loadDecisions = async () => DecisionsSchema.parse(await getJson('decisions.json'))
export const loadDrives = async () => DrivesSchema.parse(await getJson('drives.json'))
export const loadProspects = async () => z.array(ProspectSchema).parse(await getJson('prospects.json'))

/** Unique key: a player traded inside the roster window can legitimately appear once per team (e.g. an id on two teams). */
export const uid = (p: Pick<Player, 'id' | 'team'>) => `${p.id}|${p.team}`

/** The game a player's team is in, with the favourite and line as a human string. */
export function gameFor(f: Forecast, team: string): { text: string; game: Game } | null {
  const g = f.games.find((x) => x.home === team || x.away === team)
  if (!g) return null
  const fav = g.spread > 0 ? g.home : g.away
  return { game: g, text: `${g.away} @ ${g.home} · ${fav} -${Math.abs(g.spread)} · O/U ${g.total}` }
}
