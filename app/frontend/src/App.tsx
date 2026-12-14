import { useCallback, useEffect, useRef, useState } from 'react'

interface ModelMeta {
  id: string
  name: string
  method: string
  framework: string
  onnx_file: string
  onnx_size_mb: number
  total_params: number
  input_size: number
  test_acc: number
  macro_f1: number
  max_onnx_diff: number
}

interface ModelsResponse {
  classes: string[]
  seed: number
  test_count: number
  models: ModelMeta[]
}

interface TestSample {
  id: number
  class: string
  url: string
}

interface ProbItem {
  class: string
  prob: number
}

interface PredictionResult {
  model_id: string
  model_name: string
  framework: string
  predicted_class: string
  confidence: number
  is_correct: boolean | null
  latency_ms: number
  probabilities: ProbItem[]
}

interface CompareResponse {
  ground_truth: string | null
  image_source: string
  results: PredictionResult[]
}

type InputTab = 'test' | 'upload' | 'webcam'

export default function App() {
  const [meta, setMeta] = useState<ModelsResponse | null>(null)
  const [samples, setSamples] = useState<TestSample[]>([])
  const [filterClass, setFilterClass] = useState('all')
  const [tab, setTab] = useState<InputTab>('test')

  const [modelA, setModelA] = useState('exp6_mobilenetv2_ft')
  const [modelB, setModelB] = useState('exp7_vit')

  const [selectedTest, setSelectedTest] = useState<TestSample | null>(null)
  const [customFile, setCustomFile] = useState<Blob | null>(null)
  const [customPreview, setCustomPreview] = useState<string | null>(null)
  const [customTruth, setCustomTruth] = useState('')

  const [cameraOn, setCameraOn] = useState(false)
  const videoRef = useRef<HTMLVideoElement | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const fileInputRef = useRef<HTMLInputElement | null>(null)

  const [comparison, setComparison] = useState<CompareResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    fetch('/api/models')
      .then((r) => r.json())
      .then((d: ModelsResponse) => {
        setMeta(d)
        if (d.models.length >= 2) {
          const hasMob = d.models.some((m) => m.id === 'exp6_mobilenetv2_ft')
          const hasVit = d.models.some((m) => m.id === 'exp7_vit')
          setModelA(hasMob ? 'exp6_mobilenetv2_ft' : d.models[0].id)
          setModelB(hasVit ? 'exp7_vit' : d.models[d.models.length - 1].id)
        }
      })
      .catch(() => setError('Gagal memuat daftar model dari server Rust.'))
  }, [])

  useEffect(() => {
    const qs = filterClass === 'all' ? '' : `?class=${encodeURIComponent(filterClass)}`
    fetch(`/api/test-samples${qs}`)
      .then((r) => r.json())
      .then((list: TestSample[]) => {
        setSamples(list)
        if (!selectedTest && list.length > 0) {
          setSelectedTest(list[0])
        }
      })
      .catch(() => setError('Gagal memuat daftar citra test set.'))
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [filterClass])

  const stopCamera = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop())
      streamRef.current = null
    }
    setCameraOn(false)
  }, [])

  useEffect(() => stopCamera, [stopCamera])

  const runCompare = useCallback(
    async (opts?: { test?: TestSample | null; file?: Blob | null; truth?: string; mA?: string; mB?: string }) => {
      const targetA = opts?.mA ?? modelA
      const targetB = opts?.mB ?? modelB
      const file = opts?.file !== undefined ? opts.file : tab === 'test' ? null : customFile
      const test = opts?.test !== undefined ? opts.test : tab === 'test' ? selectedTest : null
      const truth = opts?.truth !== undefined ? opts.truth : customTruth

      if (!file && !test) return
      setLoading(true)
      setError(null)
      try {
        const fd = new FormData()
        fd.append('model_a', targetA)
        fd.append('model_b', targetB)
        if (file) {
          fd.append('image', file, 'input.jpg')
          if (truth) fd.append('ground_truth', truth)
        } else if (test) {
          fd.append('test_id', String(test.id))
        }
        const res = await fetch('/api/compare', { method: 'POST', body: fd })
        const body = await res.json()
        if (!res.ok) throw new Error(body.error || 'Prediksi gagal.')
        setComparison(body as CompareResponse)
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Terjadi kesalahan.')
      } finally {
        setLoading(false)
      }
    },
    [customFile, customTruth, modelA, modelB, selectedTest, tab],
  )

  useEffect(() => {
    if (tab === 'test' && selectedTest && meta) {
      void runCompare({ test: selectedTest, file: null })
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedTest?.id, modelA, modelB])

  const handleFile = (file: File) => {
    if (customPreview) URL.revokeObjectURL(customPreview)
    const url = URL.createObjectURL(file)
    setCustomFile(file)
    setCustomPreview(url)
    setTab('upload')
    void runCompare({ file, test: null })
  }

  const startCamera = async () => {
    setError(null)
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' } })
      streamRef.current = stream
      if (videoRef.current) videoRef.current.srcObject = stream
      setCameraOn(true)
    } catch {
      setError('Akses kamera ditolak atau tidak tersedia di perangkat ini.')
    }
  }

  const capturePhoto = () => {
    const video = videoRef.current
    if (!video || !video.videoWidth) return
    const canvas = document.createElement('canvas')
    canvas.width = video.videoWidth
    canvas.height = video.videoHeight
    canvas.getContext('2d')?.drawImage(video, 0, 0)
    canvas.toBlob(
      (blob) => {
        if (!blob) return
        if (customPreview) URL.revokeObjectURL(customPreview)
        setCustomFile(blob)
        setCustomPreview(URL.createObjectURL(blob))
        void runCompare({ file: blob, test: null })
      },
      'image/jpeg',
      0.92,
    )
  }

  const previewUrl = tab === 'test' ? selectedTest?.url ?? null : customPreview
  const previewLabel =
    tab === 'test'
      ? selectedTest
        ? `Test Set #${selectedTest.id} — Ground Truth: ${selectedTest.class}`
        : 'Pilih citra uji'
      : customTruth
        ? `Citra ${tab === 'webcam' ? 'Webcam' : 'Upload'} — Label Asli: ${customTruth}`
        : `Citra ${tab === 'webcam' ? 'Webcam' : 'Upload'} (tanpa label asli)`

  return (
    <div className="page">
      <header className="header">
        <div>
          <h1>Flowers299 Computer Vision Demo</h1>
          <p>Perbandingan inferensi side-by-side lintas 7 model (CNN, Transfer Learning MobileNetV2, dan ViT)</p>
        </div>
        <span className="pill">Rust Axum + ONNX Runtime · {meta?.models.length ?? 0} Model</span>
      </header>

      <div className="layout">
        <section className="card">
          <div className="tabs">
            <button
              className={`tab ${tab === 'test' ? 'active' : ''}`}
              onClick={() => {
                stopCamera()
                setTab('test')
              }}
            >
              Test Set ({meta?.test_count ?? 238})
            </button>
            <button
              className={`tab ${tab === 'upload' ? 'active' : ''}`}
              onClick={() => {
                stopCamera()
                setTab('upload')
              }}
            >
              Upload
            </button>
            <button
              className={`tab ${tab === 'webcam' ? 'active' : ''}`}
              onClick={() => setTab('webcam')}
            >
              Webcam
            </button>
          </div>

          {tab === 'test' && (
            <>
              <div className="chips">
                {['all', ...(meta?.classes ?? [])].map((c) => (
                  <button
                    key={c}
                    className={`chip ${filterClass === c ? 'active' : ''}`}
                    onClick={() => setFilterClass(c)}
                  >
                    {c === 'all' ? 'Semua' : c}
                  </button>
                ))}
              </div>
              <div className="gallery">
                {samples.map((s) => (
                  <button
                    key={s.id}
                    className={`thumb ${selectedTest?.id === s.id ? 'selected' : ''}`}
                    onClick={() => setSelectedTest(s)}
                    title={`#${s.id} ${s.class}`}
                  >
                    <img src={s.url} alt={s.class} loading="lazy" />
                    <span>{s.class}</span>
                  </button>
                ))}
              </div>
            </>
          )}

          {tab === 'upload' && (
            <>
              <div
                className="dropzone"
                onClick={() => fileInputRef.current?.click()}
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => {
                  e.preventDefault()
                  const f = e.dataTransfer.files[0]
                  if (f) handleFile(f)
                }}
              >
                <p>Klik atau tarik gambar bunga (JPG / PNG / WebP) ke sini</p>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/*"
                  hidden
                  onChange={(e) => {
                    const f = e.target.files?.[0]
                    if (f) handleFile(f)
                  }}
                />
              </div>
              <div className="field">
                <label>Label Asli (opsional untuk cek Benar/Salah)</label>
                <select value={customTruth} onChange={(e) => setCustomTruth(e.target.value)}>
                  <option value="">Tidak diketahui</option>
                  {(meta?.classes ?? []).map((c) => (
                    <option key={c} value={c}>
                      {c}
                    </option>
                  ))}
                </select>
              </div>
            </>
          )}

          {tab === 'webcam' && (
            <div className="webcam-box">
              <video ref={videoRef} autoPlay playsInline muted />
              <div className="btn-row">
                {!cameraOn ? (
                  <button className="btn primary" onClick={startCamera}>
                    Mulai Kamera
                  </button>
                ) : (
                  <>
                    <button className="btn primary" onClick={capturePhoto}>
                      Ambil Foto & Prediksi
                    </button>
                    <button className="btn" onClick={stopCamera}>
                      Hentikan
                    </button>
                  </>
                )}
              </div>
              <div className="field">
                <label>Label Asli (opsional untuk cek Benar/Salah)</label>
                <select value={customTruth} onChange={(e) => setCustomTruth(e.target.value)}>
                  <option value="">Tidak diketahui</option>
                  {(meta?.classes ?? []).map((c) => (
                    <option key={c} value={c}>
                      {c}
                    </option>
                  ))}
                </select>
              </div>
            </div>
          )}
        </section>

        <section className="card">
          <div className="controls">
            <div className="field" style={{ marginTop: 0 }}>
              <label>Model A</label>
              <select value={modelA} onChange={(e) => setModelA(e.target.value)}>
                {(meta?.models ?? []).map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name} ({m.test_acc.toFixed(2)}% · {m.onnx_size_mb} MB)
                  </option>
                ))}
              </select>
            </div>
            <div className="field" style={{ marginTop: 0 }}>
              <label>Model B</label>
              <select value={modelB} onChange={(e) => setModelB(e.target.value)}>
                {(meta?.models ?? []).map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name} ({m.test_acc.toFixed(2)}% · {m.onnx_size_mb} MB)
                  </option>
                ))}
              </select>
            </div>
            <button className="btn primary" disabled={loading || !previewUrl} onClick={() => void runCompare()}>
              {loading ? 'Memproses...' : 'Bandingkan'}
            </button>
          </div>

          {error && <div className="error-box">{error}</div>}

          {previewUrl && (
            <div className="preview-bar">
              <img src={previewUrl} alt="Preview citra uji" />
              <div className="preview-meta">
                <h3>{previewLabel}</h3>
                <p>Kelas target: {(meta?.classes ?? []).join(', ')}</p>
              </div>
            </div>
          )}

          {comparison && (
            <div className="compare-grid">
              {comparison.results.map((r) => (
                <div className="result-card" key={r.model_id + r.model_name}>
                  <div className="result-head">
                    <div>
                      <h4>{r.model_name}</h4>
                      <small>{r.framework}</small>
                    </div>
                    <span className="latency">{r.latency_ms.toFixed(1)} ms</span>
                  </div>

                  {r.is_correct === true && <span className="verdict ok">BENAR</span>}
                  {r.is_correct === false && (
                    <span className="verdict err">SALAH (Asli: {comparison.ground_truth})</span>
                  )}
                  {r.is_correct === null && <span className="verdict neutral">Tanpa Label Asli</span>}

                  <div className="pred-main">
                    <strong>{r.predicted_class}</strong>
                    <span>{(r.confidence * 100).toFixed(2)}%</span>
                  </div>

                  <div className="bars">
                    {r.probabilities.map((p, idx) => {
                      const isTruth = comparison.ground_truth === p.class
                      return (
                        <div className="bar-row" key={p.class}>
                          <span>{p.class}</span>
                          <div className="bar-track">
                            <div
                              className={`bar-fill ${idx === 0 ? 'top' : isTruth ? 'truth' : ''}`}
                              style={{ width: `${Math.max(1, p.prob * 100)}%` }}
                            />
                          </div>
                          <span className="bar-pct">{(p.prob * 100).toFixed(1)}%</span>
                        </div>
                      )
                    })}
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>
      </div>

      {meta && (
        <section className="card table-card">
          <h3>Ringkasan 7 Model ONNX Terverifikasi (SEED = {meta.seed})</h3>
          <table>
            <thead>
              <tr>
                <th>Model</th>
                <th>Framework</th>
                <th>Input</th>
                <th>Params</th>
                <th>ONNX (MB)</th>
                <th>Test Acc</th>
                <th>Macro F1</th>
                <th>Max Diff</th>
              </tr>
            </thead>
            <tbody>
              {meta.models.map((m) => (
                <tr key={m.id}>
                  <td>{m.name}</td>
                  <td>{m.framework}</td>
                  <td>{m.input_size}×{m.input_size}</td>
                  <td>{m.total_params.toLocaleString('id-ID')}</td>
                  <td>{m.onnx_size_mb.toFixed(2)}</td>
                  <td>{m.test_acc.toFixed(2)}%</td>
                  <td>{m.macro_f1.toFixed(2)}%</td>
                  <td>{m.max_onnx_diff.toExponential(1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
    </div>
  )
}
