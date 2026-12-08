import { RESULTS } from '../results'

const fmt = (v) => (v === null || v === undefined || Number.isNaN(v) ? '–' : typeof v === 'number' ? v.toFixed(v >= 10 ? 1 : 3) : v)

function Table({ t }) {
  return (
    <div className="overflow-hidden rounded-lg border border-slate-200 bg-white">
      <div className="border-b border-slate-200 px-4 py-3">
        <h3 className="font-semibold">{t.title}</h3>
        <p className="text-sm text-slate-500">{t.note}</p>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead className="bg-slate-50 text-left text-slate-600">
            <tr>
              {t.columns.map((c, i) => (
                <th key={c} className={`px-4 py-2 font-medium ${i ? 'text-right' : ''}`}>{c}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {t.rows.map((r) => (
              <tr key={r[0]} className={`border-t border-slate-100 ${r[0] === t.highlight ? 'bg-brand-50 font-medium' : ''}`}>
                {r.map((v, i) => (
                  <td key={i} className={`px-4 py-2 ${i ? 'text-right tabular-nums' : ''}`}>{i ? fmt(v) : v}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

export default function Results() {
  return (
    <section id="results" className="border-t border-slate-200 bg-white">
      <div className="mx-auto max-w-7xl px-4 py-12 sm:px-6">
        <h2 className="text-2xl font-semibold tracking-tight">Results</h2>
        <p className="mt-1 max-w-3xl text-slate-600">
          Each method is scored on pages it never saw during training. OCR accuracy (Tesseract, 1 − character error rate)
          measures what matters in practice: can the text be read by a machine after restoration?
        </p>
        <div className="mt-6 grid gap-6 xl:grid-cols-2">
          {Object.values(RESULTS).map((t) => <Table key={t.title} t={t} />)}
        </div>
      </div>
    </section>
  )
}
