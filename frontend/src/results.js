// Benchmark numbers shown on the site. Regenerate with: python scripts/export_results.py
// (reads results/*_summary.csv and rewrites this file).
export const RESULTS = {
  synthetic: {
    title: 'Synthetic test set',
    note: '50 held-out pages (never seen in training), 9 damage types.',
    columns: ['Method', 'PSNR (dB)', 'SSIM', 'OCR char. acc. (%)'],
    rows: [
      ['Damaged input', 10.26, 0.535, 52.35],
      ['U-Net Autoencoder', 29.51, 0.987, 97.68],
      ['GAN (pix2pix)', 29.2, 0.986, 97.63],
      ['Clean page (upper bound)', null, null, 99.84],
    ],
    highlight: 'U-Net Autoencoder',
  },
}
