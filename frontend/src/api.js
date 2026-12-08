// API client. VITE_API_URL points at the backend when the frontend is hosted separately
// (e.g. on Vercel); when empty, requests go to the same origin (Docker / dev proxy).
const BASE = (import.meta.env.VITE_API_URL || '').replace(/\/$/, '')

async function request(path, options) {
  let res
  try {
    res = await fetch(BASE + path, options)
  } catch {
    throw new Error('Cannot reach the server. Is the API running?')
  }
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`
    try {
      const body = await res.json()
      if (body.detail) detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
    } catch { /* not JSON */ }
    throw new Error(detail)
  }
  return res
}

export const sampleUrl = (s) => BASE + s.url

export async function getHealth() {
  return (await request('/api/health')).json()
}

export async function getMethods() {
  return (await request('/api/methods')).json()
}

export async function getSamples() {
  return (await request('/api/samples')).json()
}

function form(file, fields) {
  const fd = new FormData()
  fd.append('file', file)
  for (const [k, v] of Object.entries(fields)) fd.append(k, String(v))
  return fd
}

export async function restoreImage(file, { method, autoScale, runOcr }) {
  const res = await request('/api/restore', {
    method: 'POST',
    body: form(file, { method, auto_scale: autoScale, run_ocr: runOcr }),
  })
  return res.json()
}

export async function restorePdf(file, { method, autoScale }) {
  const res = await request('/api/restore-pdf', {
    method: 'POST',
    body: form(file, { method, auto_scale: autoScale }),
  })
  return res.blob()
}
