import HowItWorks from './components/HowItWorks'
import Results from './components/Results'
import Workspace from './components/Workspace'

const REPO_URL = import.meta.env.VITE_REPO_URL || ''
const API_DOCS = (import.meta.env.VITE_API_URL || '').replace(/\/$/, '') + '/docs'

function Header() {
  return (
    <header className="sticky top-0 z-10 border-b border-slate-200 bg-white/90 backdrop-blur">
      <div className="mx-auto flex h-14 max-w-7xl items-center justify-between px-4 sm:px-6">
        <a href="#" className="flex items-center gap-2 font-semibold">
          <img src="/favicon.svg" alt="" className="h-6 w-6" />
          DocRestore
        </a>
        <nav className="flex items-center gap-1 text-sm text-slate-600 sm:gap-4">
          <a className="rounded px-2 py-1 hover:text-ink" href="#try">Try it</a>
          <a className="rounded px-2 py-1 hover:text-ink" href="#results">Results</a>
          <a className="hidden rounded px-2 py-1 hover:text-ink sm:inline" href="#how">How it works</a>
          <a className="hidden rounded px-2 py-1 hover:text-ink sm:inline" href={API_DOCS} target="_blank" rel="noreferrer">API</a>
          {REPO_URL && (
            <a className="rounded-md border border-slate-300 px-3 py-1 hover:bg-slate-50 hover:text-ink" href={REPO_URL} target="_blank" rel="noreferrer">GitHub</a>
          )}
        </nav>
      </div>
    </header>
  )
}

function Hero() {
  return (
    <section className="border-b border-slate-200 bg-white">
      <div className="mx-auto max-w-7xl px-4 py-12 sm:px-6 sm:py-16">
        <p className="text-sm font-medium text-brand-600">Deep learning for document images</p>
        <h1 className="mt-2 max-w-3xl text-3xl font-semibold tracking-tight sm:text-5xl">
          Restore damaged documents and make them readable again.
        </h1>
        <p className="mt-4 max-w-2xl text-lg text-slate-600">
          Stains, folds, faded ink, bleed-through and noisy scans are cleaned by a U-Net autoencoder and a pix2pix GAN,
          then turned into searchable text.
        </p>
        <dl className="mt-8 grid max-w-3xl grid-cols-1 gap-4 sm:grid-cols-3">
          {[
            ['52% → 98%', 'OCR character accuracy on unseen damaged pages'],
            ['10.3 → 29.5 dB', 'PSNR against the clean page'],
            ['9 damage types', 'simulated to generate 37K training pairs'],
          ].map(([v, l]) => (
            <div key={l} className="rounded-lg border border-slate-200 p-4">
              <dt className="text-2xl font-semibold tabular-nums text-brand-700">{v}</dt>
              <dd className="mt-1 text-sm text-slate-600">{l}</dd>
            </div>
          ))}
        </dl>
        <div className="mt-8 flex flex-wrap gap-3">
          <a href="#try" className="rounded-lg bg-brand-600 px-5 py-2.5 font-medium text-white shadow-sm hover:bg-brand-700">Restore a document</a>
          <a href="#results" className="rounded-lg border border-slate-300 px-5 py-2.5 font-medium text-slate-700 hover:bg-slate-50">See the benchmarks</a>
        </div>
      </div>
    </section>
  )
}

export default function App() {
  return (
    <div className="min-h-screen">
      <Header />
      <main>
        <Hero />
        <Workspace />
        <Results />
        <HowItWorks />
      </main>
      <footer className="border-t border-slate-200 bg-white">
        <div className="mx-auto max-w-7xl px-4 py-6 text-sm text-slate-500 sm:px-6">
          DocRestore · TensorFlow, ONNX Runtime, FastAPI, React and Tesseract
        </div>
      </footer>
    </div>
  )
}
