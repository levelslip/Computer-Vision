import * as ort from 'onnxruntime-web'

export interface ModelMeta {
  id: string
  name: string
  method: string
  framework: string
  onnx_file: string
  onnx_size_mb: number
  total_params: number
  input_size: number
  layout: 'NCHW' | 'NHWC'
  preprocess: 'unit_01' | 'vit_05'
  output_type: 'logits' | 'probabilities'
  test_acc: number
  macro_f1: number
  max_onnx_diff: number
}

export interface ModelsResponse {
  classes: string[]
  seed: number
  test_count: number
  models: ModelMeta[]
}

export interface TestSample {
  id: number
  class: string
  url: string
}

export interface ProbItem {
  class: string
  prob: number
}

export type InferenceProvider = 'webgpu' | 'wasm'

export interface PredictionResult {
  model_id: string
  model_name: string
  framework: string
  predicted_class: string
  confidence: number
  is_correct: boolean | null
  latency_ms: number
  probabilities: ProbItem[]
  provider?: InferenceProvider
}

export interface DownloadProgress {
  modelId: string
  modelName: string
  loaded: number
  total: number
}

// Single-threaded WASM avoids COOP/COEP header requirements on static hosts.
ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/'
ort.env.wasm.numThreads = 1

const sessionCache = new Map<string, { session: ort.InferenceSession; provider: InferenceProvider }>()
let webgpuSupported: boolean | null = null

export async function detectWebGPU(): Promise<boolean> {
  if (webgpuSupported !== null) return webgpuSupported
  try {
    const gpu = (navigator as Navigator & { gpu?: { requestAdapter: () => Promise<unknown | null> } }).gpu
    if (!gpu) {
      webgpuSupported = false
      return false
    }
    const adapter = await gpu.requestAdapter()
    webgpuSupported = Boolean(adapter)
  } catch {
    webgpuSupported = false
  }
  return webgpuSupported
}

export function getModelProvider(modelId: string): InferenceProvider | null {
  return sessionCache.get(modelId)?.provider ?? null
}

export async function fetchStaticModels(): Promise<ModelsResponse> {
  const res = await fetch('./models/models_manifest.json')
  if (!res.ok) throw new Error('Gagal memuat models_manifest.json.')
  const data = await res.json()
  return {
    classes: data.classes,
    seed: data.seed,
    test_count: data.test_count,
    models: data.models,
  }
}

export async function fetchStaticSamples(): Promise<TestSample[]> {
  const res = await fetch('./models/test_manifest.json')
  if (!res.ok) throw new Error('Gagal memuat test_manifest.json.')
  const raw: Array<{ id: number; class: string; rel_path: string }> = await res.json()
  return raw.map((s) => ({
    id: s.id,
    class: s.class,
    url: `./test-images/${s.rel_path}`,
  }))
}

export function isModelCached(modelId: string): boolean {
  return sessionCache.has(modelId)
}

async function fetchModelBytes(
  meta: ModelMeta,
  onProgress?: (p: DownloadProgress) => void,
): Promise<Uint8Array> {
  const res = await fetch(`./models/${meta.onnx_file}`)
  if (!res.ok) throw new Error(`Gagal mengunduh model ${meta.name}.`)
  const headerTotal = Number(res.headers.get('content-length') || 0)
  const total = headerTotal > 0 ? headerTotal : Math.round(meta.onnx_size_mb * 1024 * 1024)

  if (!res.body) {
    const buf = new Uint8Array(await res.arrayBuffer())
    onProgress?.({ modelId: meta.id, modelName: meta.name, loaded: buf.byteLength, total: buf.byteLength })
    return buf
  }

  const reader = res.body.getReader()
  const chunks: Uint8Array[] = []
  let loaded = 0
  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    if (value) {
      chunks.push(value)
      loaded += value.byteLength
      onProgress?.({ modelId: meta.id, modelName: meta.name, loaded, total: Math.max(total, loaded) })
    }
  }
  const merged = new Uint8Array(loaded)
  let offset = 0
  for (const c of chunks) {
    merged.set(c, offset)
    offset += c.byteLength
  }
  return merged
}

async function getSession(
  meta: ModelMeta,
  onProgress?: (p: DownloadProgress) => void,
): Promise<{ session: ort.InferenceSession; provider: InferenceProvider }> {
  const cached = sessionCache.get(meta.id)
  if (cached) return cached
  const bytes = await fetchModelBytes(meta, onProgress)

  if (await detectWebGPU()) {
    try {
      const session = await ort.InferenceSession.create(bytes, {
        executionProviders: ['webgpu'],
      })
      const entry = { session, provider: 'webgpu' as const }
      sessionCache.set(meta.id, entry)
      return entry
    } catch {
      // Fallback transparently to CPU WASM if this model/op is unsupported on WebGPU.
    }
  }

  const session = await ort.InferenceSession.create(bytes, {
    executionProviders: ['wasm'],
  })
  const entry = { session, provider: 'wasm' as const }
  sessionCache.set(meta.id, entry)
  return entry
}

function softmax(logits: number[]): number[] {
  const maxV = Math.max(...logits)
  const exps = logits.map((v) => Math.exp(v - maxV))
  const sum = exps.reduce((a, b) => a + b, 0)
  return sum > 0 ? exps.map((v) => v / sum) : logits.map(() => 0)
}

async function decodeImage(source: Blob | string): Promise<HTMLImageElement> {
  const url = typeof source === 'string' ? source : URL.createObjectURL(source)
  const img = new Image()
  img.crossOrigin = 'anonymous'
  try {
    await new Promise<void>((resolve, reject) => {
      img.onload = () => resolve()
      img.onerror = () => reject(new Error('Gagal membaca citra.'))
      img.src = url
    })
  } finally {
    if (typeof source !== 'string') URL.revokeObjectURL(url)
  }
  return img
}

function preprocess(img: HTMLImageElement, meta: ModelMeta): ort.Tensor {
  const sz = meta.input_size
  const canvas = document.createElement('canvas')
  canvas.width = sz
  canvas.height = sz
  const ctx = canvas.getContext('2d')
  if (!ctx) throw new Error('Canvas 2D tidak tersedia.')
  ctx.drawImage(img, 0, 0, sz, sz)
  const { data: rgba } = ctx.getImageData(0, 0, sz, sz)
  const plane = sz * sz
  const isVit = meta.preprocess === 'vit_05'

  if (meta.layout === 'NCHW') {
    const out = new Float32Array(3 * plane)
    for (let i = 0; i < plane; i++) {
      const r = rgba[i * 4] / 255
      const g = rgba[i * 4 + 1] / 255
      const b = rgba[i * 4 + 2] / 255
      out[i] = isVit ? (r - 0.5) / 0.5 : r
      out[plane + i] = isVit ? (g - 0.5) / 0.5 : g
      out[2 * plane + i] = isVit ? (b - 0.5) / 0.5 : b
    }
    return new ort.Tensor('float32', out, [1, 3, sz, sz])
  }

  const out = new Float32Array(3 * plane)
  for (let i = 0; i < plane; i++) {
    const r = rgba[i * 4] / 255
    const g = rgba[i * 4 + 1] / 255
    const b = rgba[i * 4 + 2] / 255
    out[i * 3] = isVit ? (r - 0.5) / 0.5 : r
    out[i * 3 + 1] = isVit ? (g - 0.5) / 0.5 : g
    out[i * 3 + 2] = isVit ? (b - 0.5) / 0.5 : b
  }
  return new ort.Tensor('float32', out, [1, sz, sz, 3])
}

export async function runStaticCompare(
  source: Blob | string,
  models: ModelMeta[],
  classes: string[],
  groundTruth: string | null,
  onProgress?: (p: DownloadProgress | null) => void,
): Promise<PredictionResult[]> {
  const img = await decodeImage(source)
  const results: PredictionResult[] = []

  for (const meta of models) {
    const needsDownload = !sessionCache.has(meta.id)
    const { session, provider } = await getSession(
      meta,
      needsDownload ? (p) => onProgress?.(p) : undefined,
    )
    if (needsDownload) onProgress?.(null)

    const t0 = performance.now()
    const input = preprocess(img, meta)
    const inputName = session.inputNames[0]
    const outputName = session.outputNames[0]
    const outputs = await session.run({ [inputName]: input })
    const raw = Array.from(outputs[outputName].data as Float32Array)
    const latencyMs = performance.now() - t0

    const probs = meta.output_type === 'logits' ? softmax(raw) : raw
    let bestIdx = 0
    for (let i = 1; i < probs.length; i++) {
      if (probs[i] > probs[bestIdx]) bestIdx = i
    }
    const predictedClass = classes[bestIdx]
    results.push({
      model_id: meta.id,
      model_name: meta.name,
      framework: meta.framework,
      predicted_class: predictedClass,
      confidence: probs[bestIdx],
      is_correct: groundTruth ? predictedClass === groundTruth : null,
      latency_ms: latencyMs,
      probabilities: classes.map((c, idx) => ({ class: c, prob: probs[idx] ?? 0 })),
      provider,
    })
  }
  return results
}
