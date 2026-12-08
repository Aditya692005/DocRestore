import { useEffect, useMemo, useState } from 'react'
import { getHealth, getMethods, getSamples, restoreImage, restorePdf, sampleUrl } from '../api'
import CompareSlider from './CompareSlider'
import Dropzone from './Dropzone'
import OcrPanel from './OcrPanel'

const isPdf = (f) => f && (f.type === 'application/pdf' || f.name.toLowerCase().endsWith('.pdf'))

function download(href, name) {
  const a = document.createElement('a')
  a.href = href
  a.download = name
  a.click()
}

function Stat({ label, value, hint }) {
  return (
    <div className="rounded-lg border border-slate-200 bg-white px-3 py-2">
      <div className="text-xs text-slate-500">{label}</div>
      <div className="text-lg font-semibold tabular-nums text-ink">{value}</div>
      {hint && <div className="text-xs text-slate-500">{hint}</div>}
    </div>
  )
}

export default function Workspace() {
  const [health, setHealth] = useState(null)
  const [methods, setMethods] = useState([])
  const [samples, setSamples] = useState([])
  const [loadError, setLoadError] = useState('')

  const [file, setFile] = useState(null)
  const [method, setMethod] = useState('')
  const [autoScale, setAutoScale] = useState(false)
  const [runOcr, setRunOcr] = useState(true)

  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)
  const [pdfUrl, setPdfUrl] = useState('')

  useEffect(() => {
    Promise.all([getHealth(), getMethods(), getSamples()])
      .then(([h, m, s]) => {
        setHealth(h)
        setMethods(m)
        setSamples(s)
        setMethod((m.find((x) => x.kind === 'neural') || m[0])?.id || '')
      })
      .catch((e) => setLoadError(e.message))
  }, [])

  useEffect(() => () => pdfUrl && URL.revokeObjectURL(pdfUrl), [pdfUrl])

  const selected = methods.find((m) => m.id === method)
  const groups = useMemo(() => ({
    neural: methods.filter((m) => m.kind === 'neural'),
    classical: methods.filter((m) => m.kind === 'classical'),
  }), [methods])

  const chooseFile = (f) => {
    setFile(f)
    setResult(null)
    setPdfUrl('')
    setError('')
  }

  const chooseSample = async (s) => {
    const blob = await (await fetch(sampleUrl(s))).blob()
    chooseFile(new File([blob], s.name, { type: blob.type || 'image/png' }))
  }

  const run = async () => {
    if (!file || !method) return
    setBusy(true)
    setError('')
    setResult(null)
    setPdfUrl('')
    try {
      if (isPdf(file)) {
        const blob = await restorePdf(file, { method, autoScale })
        setPdfUrl(URL.createObjectURL(blob))
      } else {
        setResult(await restoreImage(file, { method, autoScale, runOcr }))
      }
    } catch (e) {
      setError(e.message)
    } finally {
      setBusy(false)
    }
  }

  const baseName = file ? file.name.replace(/\.[^.]+$/, '') : 'document'

  return (
    <section id="try" className="mx-auto max-w-7xl px-4 py-10 sm:px-6">
      <div className="mb-6 flex flex-wrap items-end justify-between gap-3">
        <div>
          <h2 className="text-2xl font-semibold tracking-tight">Try it</h2>
          <p className="mt-1 text-slate-600">Upload a damaged page, pick a method and compare the result side by side.</p>
        </div>
        {health && (
          <div className="flex items-center gap-2 text-sm text-slate-600">
            <span className="h-2 w-2 rounded-full bg-emerald-500" />
            API online · v{health.version}{!health.ocr && ' · OCR unavailable'}
          </div>
        )}
      </div>

      {loadError && (
        <div className="mb-6 rounded-lg border border-red-200 bg-red-50 p-4 text-sm text-red-800">
          Could not load the API: {loadError}
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-[340px_1fr]">
        {/* ---------------- controls ---------------- */}
        <div className="space-y-5">
          <Dropzone file={file} onFile={chooseFile} />

          {samples.length > 0 && (
            <div>
              <div className="mb-2 text-sm font-medium text-slate-700">Or use a sample</div>
              <div className="grid grid-cols-4 gap-2">
                {samples.map((s) => (
                  <button
                    key={s.name}
                    type="button"
                    onClick={() => chooseSample(s)}
                    title={s.name}
                    className={`overflow-hidden rounded-md border bg-white transition hover:border-brand-500 focus:outline-none focus:ring-2 focus:ring-brand-500 ${
                      file?.name === s.name ? 'border-brand-500 ring-2 ring-brand-500' : 'border-slate-200'
                    }`}
                  >
                    <img src={sampleUrl(s)} alt={s.name} className="aspect-[3/4] w-full object-cover object-top" />
                  </button>
                ))}
              </div>
            </div>
          )}

          <div>
            <label htmlFor="method" className="mb-2 block text-sm font-medium text-slate-700">Method</label>
            <select
              id="method"
              value={method}
              onChange={(e) => setMethod(e.target.value)}
              className="w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm focus:border-brand-500 focus:outline-none focus:ring-2 focus:ring-brand-500/30"
            >
              {groups.neural.length > 0 && (
                <optgroup label="Deep learning">
                  {groups.neural.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
                </optgroup>
              )}
              <optgroup label="Classical baselines">
                {groups.classical.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
              </optgroup>
            </select>
            {selected && <p className="mt-1.5 text-xs text-slate-500">{selected.description}</p>}
            {methods.length > 0 && groups.neural.length === 0 && (
              <p className="mt-1.5 text-xs text-amber-700">No neural models are loaded on the server, so only classical methods are available.</p>
            )}
          </div>

          <div className="space-y-3">
            <label className="flex items-start gap-3 text-sm">
              <input type="checkbox" className="mt-0.5 h-4 w-4 accent-brand-600" checked={autoScale} onChange={(e) => setAutoScale(e.target.checked)} />
              <span>
                <span className="font-medium text-slate-800">Auto-fit text size</span>
                <span className="block text-xs text-slate-500">Rescales the page so its text matches the size the model was trained on. Helps with photos and very small or large print.</span>
              </span>
            </label>
            <label className="flex items-start gap-3 text-sm">
              <input type="checkbox" className="mt-0.5 h-4 w-4 accent-brand-600" checked={runOcr} onChange={(e) => setRunOcr(e.target.checked)} disabled={isPdf(file)} />
              <span>
                <span className="font-medium text-slate-800">Read the text (OCR)</span>
                <span className="block text-xs text-slate-500">Runs Tesseract on the original and the restored page, so you can compare.</span>
              </span>
            </label>
          </div>

          <button
            type="button"
            onClick={run}
            disabled={!file || !method || busy}
            className="flex w-full items-center justify-center gap-2 rounded-lg bg-brand-600 px-4 py-2.5 font-medium text-white shadow-sm transition hover:bg-brand-700 disabled:cursor-not-allowed disabled:bg-slate-300"
          >
            {busy && <span className="h-4 w-4 animate-spin rounded-full border-2 border-white/40 border-t-white" />}
            {busy ? 'Restoring…' : isPdf(file) ? 'Restore PDF' : 'Restore'}
          </button>

          {error && <div className="rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-800">{error}</div>}
        </div>

        {/* ---------------- results ---------------- */}
        <div className="min-w-0">
          {!result && !pdfUrl && (
            <div className="flex h-full min-h-80 flex-col items-center justify-center rounded-lg border border-dashed border-slate-300 bg-white p-8 text-center text-slate-500">
              <svg className="mb-3 h-10 w-10 text-slate-300" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5"><rect x="5" y="3" width="14" height="18" rx="2" /><path d="M9 8h6M9 12h6M9 16h4" strokeLinecap="round" /></svg>
              {busy ? 'Working on it. Large pages and OCR take a few seconds.' : 'The restored page will appear here.'}
            </div>
          )}

          {pdfUrl && (
            <div className="rounded-lg border border-slate-200 bg-white p-6">
              <h3 className="text-lg font-semibold">Your searchable PDF is ready</h3>
              <p className="mt-1 text-sm text-slate-600">
                Every page was restored with <b>{selected?.name}</b> and given an invisible text layer, so you can search and copy its text.
              </p>
              <div className="mt-4 flex flex-wrap gap-3">
                <button type="button" onClick={() => download(pdfUrl, `${baseName}_restored.pdf`)} className="rounded-lg bg-brand-600 px-4 py-2 text-sm font-medium text-white hover:bg-brand-700">Download PDF</button>
                <a href={pdfUrl} target="_blank" rel="noreferrer" className="rounded-lg border border-slate-300 px-4 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50">Open in new tab</a>
              </div>
            </div>
          )}

          {result && (
            <div className="space-y-4">
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                <Stat label="Method" value={result.method.name} />
                <Stat label="Restoration time" value={`${result.seconds.toFixed(2)} s`} hint={`${result.width}×${result.height} px`} />
                {result.ocr ? (
                  <>
                    <Stat label="Words recognised" value={`${result.ocr.words_before} → ${result.ocr.words_after}`} hint="original → restored" />
                    <Stat label="OCR time" value={`${result.ocr.seconds.toFixed(2)} s`} hint="both pages" />
                  </>
                ) : (
                  <Stat label="Edge sharpness" value={`${result.sharpness.original.toFixed(3)} → ${result.sharpness.restored.toFixed(3)}`} />
                )}
              </div>

              <CompareSlider
                before={`data:image/png;base64,${result.original}`}
                after={`data:image/png;base64,${result.restored}`}
                afterLabel={result.method.name}
              />

              <div className="flex flex-wrap gap-3">
                <button type="button" onClick={() => download(`data:image/png;base64,${result.restored}`, `${baseName}_restored.png`)} className="rounded-lg bg-brand-600 px-4 py-2 text-sm font-medium text-white hover:bg-brand-700">Download restored PNG</button>
              </div>

              {result.ocr && <OcrPanel ocr={result.ocr} />}
            </div>
          )}
        </div>
      </div>
    </section>
  )
}
