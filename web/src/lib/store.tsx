import { type ReactNode, createContext, useContext, useEffect, useState } from 'react'
import { type DataIndex, type Forecast, loadForecast, loadIndex } from './data'

interface Ctx {
  index: DataIndex | null
  file: string | null
  setFile: (f: string) => void
  fc: Forecast | null
  err: string | null
}
const C = createContext<Ctx>({ index: null, file: null, setFile: () => {}, fc: null, err: null })
export const useForecast = () => useContext(C)

export function ForecastProvider({ children }: { children: ReactNode }) {
  const [index, setIndex] = useState<DataIndex | null>(null)
  const [file, setFile] = useState<string | null>(null)
  const [fc, setFc] = useState<Forecast | null>(null)
  const [err, setErr] = useState<string | null>(null)
  useEffect(() => {
    loadIndex()
      .then((ix) => {
        setIndex(ix)
        const live = ix.forecasts.filter((f) => !f.replay)
        setFile((live.at(-1) ?? ix.forecasts.at(-1))?.file ?? null)
      })
      .catch((e) => setErr(String(e)))
  }, [])
  useEffect(() => {
    if (!file) return
    loadForecast(file).then(setFc).catch((e) => setErr(String(e)))
  }, [file])
  return <C.Provider value={{ index, file, setFile, fc, err }}>{children}</C.Provider>
}

/** Load a JSON resource once per mount; returns [data, error]. */
export function useResource<T>(loader: () => Promise<T>): { data: T | null; err: string | null } {
  const [data, setData] = useState<T | null>(null)
  const [err, setErr] = useState<string | null>(null)
  useEffect(() => {
    let live = true
    loader().then((d) => live && setData(d)).catch((e) => live && setErr(String(e)))
    return () => {
      live = false
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])
  return { data, err }
}
