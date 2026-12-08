import { useCallback, useRef, useState } from 'react'

// Before/after image comparison: drag the handle (or use the arrow keys) to reveal either side.
export default function CompareSlider({ before, after, beforeLabel = 'Original', afterLabel = 'Restored' }) {
  const [pos, setPos] = useState(50)
  const box = useRef(null)
  const dragging = useRef(false)

  const move = useCallback((clientX) => {
    const r = box.current?.getBoundingClientRect()
    if (!r) return
    setPos(Math.min(100, Math.max(0, ((clientX - r.left) / r.width) * 100)))
  }, [])

  const onPointerDown = (e) => {
    dragging.current = true
    e.currentTarget.setPointerCapture(e.pointerId)
    move(e.clientX)
  }
  const onPointerMove = (e) => dragging.current && move(e.clientX)
  const onPointerUp = () => { dragging.current = false }
  const onKeyDown = (e) => {
    if (e.key === 'ArrowLeft') setPos((p) => Math.max(0, p - 5))
    if (e.key === 'ArrowRight') setPos((p) => Math.min(100, p + 5))
  }

  return (
    <div
      ref={box}
      className="checker relative w-full cursor-ew-resize select-none overflow-hidden rounded-lg border border-slate-200 touch-none"
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
    >
      <img src={after} alt={afterLabel} className="block w-full" draggable={false} />
      <img
        src={before}
        alt={beforeLabel}
        className="absolute inset-0 block h-full w-full"
        style={{ clipPath: `inset(0 ${100 - pos}% 0 0)` }}
        draggable={false}
      />
      <span className="absolute left-2 top-2 rounded bg-slate-900/75 px-2 py-0.5 text-xs font-medium text-white">{beforeLabel}</span>
      <span className="absolute right-2 top-2 rounded bg-brand-700/90 px-2 py-0.5 text-xs font-medium text-white">{afterLabel}</span>
      <div className="absolute inset-y-0 w-0.5 bg-white shadow-[0_0_0_1px_rgba(15,23,42,0.35)]" style={{ left: `${pos}%` }}>
        <button
          type="button"
          role="slider"
          aria-label="Comparison position"
          aria-valuenow={Math.round(pos)}
          aria-valuemin={0}
          aria-valuemax={100}
          onKeyDown={onKeyDown}
          className="absolute left-1/2 top-1/2 flex h-9 w-9 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border border-slate-300 bg-white text-slate-600 shadow-md focus:outline-none focus:ring-2 focus:ring-brand-500"
        >
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round"><path d="M9 6l-6 6 6 6M15 6l6 6-6 6" /></svg>
        </button>
      </div>
    </div>
  )
}
