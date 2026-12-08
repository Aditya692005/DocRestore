const STEPS = [
  {
    title: 'Synthetic training data',
    body: '500 pages of real English text are rendered in random fonts, then damaged with 9 simulated effects: stains, folds, tears, ink bleed-through, fading, aging, blur, noise and JPEG artifacts. This gives 37K perfectly aligned damaged/clean patch pairs.',
  },
  {
    title: 'U-Net autoencoder',
    body: 'A 7.8M-parameter U-Net learns to map damaged 128×128 patches to clean ones. Skip connections carry thin letter strokes straight to the decoder, and an L1 loss keeps text sharp.',
  },
  {
    title: 'GAN fine-tuning',
    body: 'The U-Net is then trained against a PatchGAN discriminator that judges whether 46×46 regions look like real clean text, a pix2pix-style adversarial objective.',
  },
  {
    title: 'Seamless full pages',
    body: 'Pages of any size are covered with overlapping windows, and the outputs are blended with a Hann window, which removes the seams that appear between independently restored tiles.',
  },
  {
    title: 'Served with ONNX',
    body: 'The models are exported to ONNX and served by a FastAPI backend with onnxruntime. There is no TensorFlow at inference time, so the container is small and starts quickly on a CPU.',
  },
  {
    title: 'Searchable output',
    body: 'Restored pages go through Tesseract OCR. PDFs come back with an invisible text layer, so a damaged scan becomes a searchable document.',
  },
]

export default function HowItWorks() {
  return (
    <section id="how" className="border-t border-slate-200">
      <div className="mx-auto max-w-7xl px-4 py-12 sm:px-6">
        <h2 className="text-2xl font-semibold tracking-tight">How it works</h2>
        <ol className="mt-6 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {STEPS.map((s, i) => (
            <li key={s.title} className="rounded-lg border border-slate-200 bg-white p-5">
              <div className="flex items-center gap-3">
                <span className="flex h-7 w-7 items-center justify-center rounded-full bg-brand-100 text-sm font-semibold text-brand-700">{i + 1}</span>
                <h3 className="font-semibold">{s.title}</h3>
              </div>
              <p className="mt-2 text-sm leading-relaxed text-slate-600">{s.body}</p>
            </li>
          ))}
        </ol>
      </div>
    </section>
  )
}
