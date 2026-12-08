import { useState } from 'react'

export default function OcrPanel({ ocr }) {
  const [tab, setTab] = useState('after')
  const [copied, setCopied] = useState(false)
  const text = tab === 'after' ? ocr.after : ocr.before

  const copy = async () => {
    await navigator.clipboard.writeText(text)
    setCopied(true)
    setTimeout(() => setCopied(false), 1500)
  }

  const tabClass = (t) =>
    `rounded-md px-3 py-1.5 text-sm font-medium transition ${tab === t ? 'bg-white text-ink shadow-sm' : 'text-slate-600 hover:text-ink'}`

  return (
    <div className="rounded-lg border border-slate-200 bg-white">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 p-2">
        <div className="flex gap-1 rounded-lg bg-slate-100 p-1">
          <button type="button" className={tabClass('after')} onClick={() => setTab('after')}>
            Restored · {ocr.words_after} words
          </button>
          <button type="button" className={tabClass('before')} onClick={() => setTab('before')}>
            Original · {ocr.words_before} words
          </button>
        </div>
        <button type="button" onClick={copy} className="rounded-md px-3 py-1.5 text-sm text-slate-600 hover:bg-slate-100 hover:text-ink">
          {copied ? 'Copied' : 'Copy text'}
        </button>
      </div>
      <pre className="max-h-72 overflow-auto whitespace-pre-wrap p-4 font-mono text-[13px] leading-relaxed text-slate-800">
        {text.trim() || '(no text recognised)'}
      </pre>
    </div>
  )
}
