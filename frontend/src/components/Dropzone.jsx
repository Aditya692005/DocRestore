import { useRef, useState } from 'react'

const ACCEPT = 'image/png,image/jpeg,image/bmp,image/tiff,image/webp,application/pdf'

export default function Dropzone({ file, onFile }) {
  const input = useRef(null)
  const [over, setOver] = useState(false)

  const pick = (files) => {
    const f = files?.[0]
    if (f) onFile(f)
  }

  return (
    <div
      role="button"
      tabIndex={0}
      onClick={() => input.current?.click()}
      onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && input.current?.click()}
      onDragOver={(e) => { e.preventDefault(); setOver(true) }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => { e.preventDefault(); setOver(false); pick(e.dataTransfer.files) }}
      className={`flex cursor-pointer flex-col items-center justify-center rounded-lg border-2 border-dashed px-4 py-7 text-center transition focus:outline-none focus:ring-2 focus:ring-brand-500 ${
        over ? 'border-brand-500 bg-brand-50' : 'border-slate-300 bg-white hover:border-brand-500 hover:bg-brand-50/50'
      }`}
    >
      <svg className="mb-2 h-8 w-8 text-slate-400" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round">
        <path d="M12 16V4M7 9l5-5 5 5M4 16v3a1 1 0 001 1h14a1 1 0 001-1v-3" />
      </svg>
      {file ? (
        <>
          <p className="max-w-full truncate text-sm font-medium text-slate-800">{file.name}</p>
          <p className="text-xs text-slate-500">{(file.size / 1e6).toFixed(2)} MB · click to change</p>
        </>
      ) : (
        <>
          <p className="text-sm font-medium text-slate-800">Drop a scan or photo here, or click to browse</p>
          <p className="mt-0.5 text-xs text-slate-500">PNG, JPEG, BMP, TIFF, WebP or a PDF (up to 10 pages)</p>
        </>
      )}
      <input ref={input} type="file" accept={ACCEPT} className="hidden" onChange={(e) => pick(e.target.files)} />
    </div>
  )
}
