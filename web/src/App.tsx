import { lazy } from 'react'
import { HashRouter, Navigate, Route, Routes } from 'react-router-dom'
import { Shell } from './components/Shell'
import { ForecastProvider } from './lib/store'
import { Compare } from './screens/Compare'
import { Forecast } from './screens/Forecast'
import { Lineup } from './screens/Lineup'

// The data-heavy screens load on demand (their 3D scenes are separate chunks again).
const Games = lazy(() => import('./screens/Games').then((m) => ({ default: m.Games })))
const Decide = lazy(() => import('./screens/Decide').then((m) => ({ default: m.Decide })))
const Record = lazy(() => import('./screens/Record').then((m) => ({ default: m.Record })))
const Prospects = lazy(() => import('./screens/Prospects').then((m) => ({ default: m.Prospects })))

import { Suspense } from 'react'
import { DotAssemble } from './components/ui'

export default function App() {
  return (
    <HashRouter>
      <ForecastProvider>
        <Shell>
          <Suspense fallback={<div className="card p-4"><DotAssemble label="loading" height={320} /></div>}>
            <Routes>
              <Route path="/" element={<Navigate to="/forecast" replace />} />
              <Route path="/forecast" element={<Forecast />} />
              <Route path="/player/:id" element={<Forecast />} />
              <Route path="/compare" element={<Compare />} />
              <Route path="/lineup" element={<Lineup />} />
              <Route path="/games" element={<Games />} />
              <Route path="/decide" element={<Decide />} />
              <Route path="/record" element={<Record />} />
              <Route path="/prospects" element={<Prospects />} />
              <Route path="*" element={<Navigate to="/forecast" replace />} />
            </Routes>
          </Suspense>
        </Shell>
      </ForecastProvider>
    </HashRouter>
  )
}
