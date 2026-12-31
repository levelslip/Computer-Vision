import { useCallback, useEffect, useRef, useState } from 'react'
import {
  detectWebGPU,
  fetchStaticModels,
  fetchStaticSamples,
  isModelCached,
  runStaticCompare,
  type DownloadProgress,
  type ModelMeta,
  type ModelsResponse,
  type PredictionResult,
  type TestSample,
} from './onnxClient'

const STATIC_MODE = import.meta.env.VITE_STATIC_MODE === 'true'
const DEFAULT_STATIC_MODEL = 'exp6_mobilenetv2_ft'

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
  const [selectedIds, setSelectedIds] = useState<string[]>([DEFAULT_STATIC_MODEL])
  const [dlProgress, setDlProgress] = useState<DownloadProgress | null>(null)
  const [hasWebGPU, setHasWebGPU] = useState<boolean | null>(null)

  useEffect(() => {
    if (STATIC_MODE) {
      detectWebGPU().then(setHasWebGPU)
    }
  }, [])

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
    const load = STATIC_MODE
      ? fetchStaticModels()
      : fetch('/api/models').then((r) => r.json())
    load
      .then((data: ModelsResponse) => {
        setMeta(data)
        if (STATIC_MODE && !data.models.some((m) => m.id === DEFAULT_STATIC_MODEL)) {
          setSelectedIds(data.models[0] ? [data.models[0].id] : [])
        }
      })
      .catch(() =>
        setError(
          STATIC_MODE
            ? 'Gagal memuat daftar model.'
            : 'Gagal memuat daftar model dari server Rust.',
        ),
      )
  }, [])

  useEffect(() => {
    const load = STATIC_MODE
      ? fetchStaticSamples()
      : fetch('/api/test-samples').then((r) => r.json())
    load
      .then((list: TestSample[]) => {
        setSamples(list)
        setSelectedTest(list[0] ?? null)
      })
      .catch(() => setError('Galeri gagal dimuat. Muat ulang halaman untuk mencoba lagi.'))
  }, [])
  const stopCamera = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop())
      streamRef.current = null
    }
    setCameraOn(false)
  }, [])

  useEffect(() => stopCamera, [stopCamera])

  const [retry, setRetry] = useState(0)
  useEffect(() => {
    setDlProgress(null)
    if (!STATIC_MODE) setComparison(null)
    const test = tab === 'test' ? selectedTest : null
    const file = tab === 'test' ? null : customFile
    if (!meta || (!test && !file)) {
      setLoading(false)
      return
    }

    if (STATIC_MODE) {
      const chosenModels: ModelMeta[] = meta.models.filter((m) => selectedIds.includes(m.id))
      if (chosenModels.length === 0) {
        setLoading(false)
        return
      }
      let cancelled = false
      const gt = test ? test.class : customTruth || null
      const source = test ? test.url : file!
      setLoading(true)
      setError(null)
      runStaticCompare(source, chosenModels, meta.classes, gt, (p) => {
        if (!cancelled) setDlProgress(p)
      })
        .then((results) => {
          if (!cancelled) {
            setComparison({
              ground_truth: gt,
              image_source: test ? 'test_set' : tab,
              results,
            })
          }
        })
        .catch((err) => {
          if (!cancelled) setError(err?.message || 'Prediksi gagal.')
        })
        .finally(() => {
          if (!cancelled) {
            setLoading(false)
            setDlProgress(null)
          }
        })
      return () => {
        cancelled = true
      }
    }

    const controller = new AbortController()
    const fd = new FormData()
    fd.append('all_models', 'true')
    if (test) fd.append('test_id', String(test.id))
    if (file) {
      fd.append('image', file, 'input.jpg')
      if (customTruth) fd.append('ground_truth', customTruth)
    }
    setLoading(true)
    setError(null)
    fetch('/api/compare', { method: 'POST', body: fd, signal: controller.signal })
      .then(async (res) => {
        const body = await res.json()
        if (!res.ok) throw new Error(body.error || 'Prediksi gagal.')
        if (!controller.signal.aborted) setComparison(body)
      })
      .catch((err) => {
        if (!controller.signal.aborted) setError(err.message)
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false)
      })
    return () => controller.abort()
  }, [meta, tab, selectedTest, customFile, customTruth, retry, selectedIds])

  const toggleModel = (id: string) => {
    setSelectedIds((prev) =>
      prev.includes(id)
        ? prev.length > 1
          ? prev.filter((item) => item !== id)
          : prev
        : [...prev, id],
    )
  }

  useEffect(() => () => {
    if (customPreview) URL.revokeObjectURL(customPreview)
  }, [customPreview])

  const chooseSource = (source: InputTab) => {
    if (source === tab) return
    stopCamera()
    setCustomFile(null)
    setCustomPreview(null)
    setCustomTruth('')
    if (meta) setError(null)
    setTab(source)
  }
  const handleFile = (file: Blob) => {
    setCustomFile(file)
    setCustomPreview(URL.createObjectURL(file))
  }
  const startCamera = async () => {
    setError(null)
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' } })
      if (!videoRef.current) {
        stream.getTracks().forEach((track) => track.stop())
        return
      }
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
        stopCamera()
        handleFile(blob)
      },
      'image/jpeg',
      0.92,
    )
  }

  const previewUrl = tab === 'test' ? selectedTest?.url ?? null : customPreview
  const truth = tab === 'test' ? selectedTest?.class : customTruth
  const visible = samples.filter(s => filterClass === 'all' || s.class === filterClass)
  return (
    <main>
      <header>
        <svg width="38" height="38" viewBox="-22 -22 44 44" aria-hidden="true">
          {[0,60,120,180,240,300].map(a =>
            <ellipse key={a} transform={`rotate(${a})`} cy="-11" rx="5.6" ry="10" fill="currentColor" />)}
          <circle r="5" fill="#edba46" stroke="white" strokeWidth="2"/>
        </svg>
        Flowers299
        <a href="#models">Daftar model</a>
      </header>
      <div className="intro">
        <h1>Perbandingan model</h1>
        <nav aria-label="Sumber foto">
          {(['test','upload','webcam'] as const).map((source,i) =>
            <button key={source} aria-pressed={tab === source} onClick={() => chooseSource(source)}>
              {['Galeri','Unggah','Kamera'][i]}
            </button>)}
        </nav>
      </div>
      <div className="workspace">
        <section aria-label="Foto bunga">
          <div className="photo" onDragOver={e => e.preventDefault()} onDrop={e => {
            e.preventDefault()
            const file = e.dataTransfer.files[0]
            if (tab === 'upload' && file) handleFile(file)
          }}>
            {tab === 'webcam' && <video hidden={!cameraOn} ref={videoRef} autoPlay playsInline muted />}
            {previewUrl && !cameraOn && <img src={previewUrl} alt={truth || 'Foto bunga'} />}
            {tab === 'upload' && <>
              <input type="file" hidden accept="image/*" ref={fileInputRef} onChange={e => {
                const file = e.target.files?.[0]
                if (file) handleFile(file)
                e.target.value = ''
              }}/>
              <button onClick={() => fileInputRef.current?.click()}>{previewUrl ? 'Ganti foto' : 'Pilih atau tarik foto ke sini'}</button>
            </>}
            {tab === 'webcam' && (cameraOn ?
              <div><button onClick={capturePhoto}>Ambil foto</button> <button onClick={stopCamera}>Hentikan</button></div>
              : <button onClick={startCamera}>{previewUrl ? 'Foto ulang' : 'Buka kamera'}</button>)}
          </div>
          {tab === 'test' ? selectedTest && (
            <div className="caption">
              <div><small>Label asli</small><h2>{truth}</h2></div>
              <a href="#gallery">Foto #{selectedTest.id} · Ganti foto</a>
            </div>
          ) : <label>Label asli (opsional)
            <select value={customTruth} onChange={e => setCustomTruth(e.target.value)}>
              <option value="">Tidak diketahui</option>
              {meta?.classes.map(c => <option key={c}>{c}</option>)}
            </select>
          </label>}
        </section>
        <section aria-label="Hasil perbandingan" aria-busy={loading}>
          {STATIC_MODE && meta && (
            <div className="model-picker" aria-label="Pilih model untuk dimuat di browser">
              <div className="model-picker-head">
                <div>
                  <strong>Pilih model</strong>
                  <span className="engine-badge">
                    {hasWebGPU === null
                      ? 'Mendeteksi engine…'
                      : hasWebGPU
                        ? 'WebGPU aktif'
                        : 'WASM CPU'}
                  </span>
                </div>
                <span className="picker-hint">{selectedIds.length}/{meta.models.length} dipilih</span>
              </div>
              <div className="model-grid">
                {meta.models.map((m) => {
                  const active = selectedIds.includes(m.id)
                  const cached = isModelCached(m.id)
                  const shortName = m.name.replace(/^Exp [0-9]+: /, '')
                  return (
                    <button
                      key={m.id}
                      type="button"
                      className={active ? 'model-chip active' : 'model-chip'}
                      aria-pressed={active}
                      onClick={() => toggleModel(m.id)}
                    >
                      <span className="chip-name">{shortName}</span>
                      <span className="chip-meta">
                        {cached ? '✓ ' : ''}
                        {m.onnx_size_mb.toFixed(1)} MB
                      </span>
                    </button>
                  )
                })}
              </div>
            </div>
          )}
          {dlProgress && (
            <div className="dl-progress" role="status">
              <div className="dl-meta">
                <span>Mengunduh {dlProgress.modelName}</span>
                <span>
                  {(dlProgress.loaded / 1_000_000).toFixed(1)} / {(dlProgress.total / 1_000_000).toFixed(1)} MB
                  {' '}({Math.min(100, Math.round((dlProgress.loaded / dlProgress.total) * 100))}%)
                </span>
              </div>
              <progress max={dlProgress.total} value={dlProgress.loaded} />
            </div>
          )}
          {comparison && <>
            <div className="summary">
              <h2>Hasil prediksi</h2>
              <span>{comparison.ground_truth
                ? `${comparison.results.filter(r => r.is_correct).length} dari ${comparison.results.length} benar`
                : `${comparison.results.length} model`}</span>
            </div>
            <div className="columns headings" aria-hidden="true">
              <span>Model</span><span>Prediksi</span><span>Keyakinan</span><span>Waktu</span>
            </div>
            {comparison.results.map(r => (
              <details key={r.model_id}>
                <summary className="columns">
                  <span className="model">{r.model_name.replace(/^Exp [0-9]+: /, '')}</span>
                  <span className={r.is_correct === false ? 'species wrong' : 'species'}>
                    {r.predicted_class}
                    {r.is_correct !== null && <small>{r.is_correct ? '✓ Benar' : '× Salah'}</small>}
                  </span>
                  <span className="score">{(r.confidence * 100).toFixed(2)}%
                    <meter min="0" max="1" value={r.confidence} aria-label="Keyakinan" />
                  </span>
                  <span className="time">{r.latency_ms.toFixed(1)} ms</span>
                </summary>
                <div className="breakdown">
                  {meta?.classes.map(c => {
                    const p = r.probabilities.find(item => item.class === c)
                    if (!p) return null
                    return <div key={c} className={c === r.predicted_class ? 'row best' : 'row'}>
                      {c}<span>{(p.prob * 100).toFixed(1)}%</span>
                      <div><div style={{width: `${p.prob * 100}%`}} /></div>
                    </div>
                  })}
                </div>
              </details>
            ))}
          </>}
          <div role="status">
            {error ? <p>{error} <button onClick={() => meta && previewUrl ? setRetry(retry+1) : location.reload()}>Coba lagi</button></p>
            : loading && !dlProgress ? (STATIC_MODE ? 'Menjalankan inferensi ONNX di browser…' : 'Membandingkan semua model…')
            : !comparison && !dlProgress && (tab === 'test' ? 'Memuat foto…' : 'Pilih atau ambil foto untuk melihat hasil model terpilih.')}
          </div>
        </section>
      </div>
      {tab === 'test' && <section id="gallery">
        <div className="intro">
          <h2>Galeri uji ({visible.length})</h2>
          <div className="filters">
            {['all', ...(meta?.classes ?? [])].map(c =>
              <button key={c} aria-pressed={filterClass === c} onClick={() => setFilterClass(c)}>
                {c === 'all' ? 'Semua' : c}
              </button>)}
          </div>
        </div>
        <div className="gallery" key={filterClass}>
          {visible.map(s => <button key={s.id} aria-pressed={selectedTest?.id === s.id}
            onClick={() => {
              setSelectedTest(s)
              document.querySelector('h1')?.scrollIntoView()
            }}>
            <img src={s.url} loading="lazy" alt={s.class}/>#{s.id}
          </button>)}
        </div>
      </section>}
      {meta && <section id="models">
        <h2>Daftar model</h2>
        <p>Akurasi pada {meta.test_count} foto uji · Seed {meta.seed}</p>
        <div className="scroll">
<table>
            <thead>
              <tr>
                <th>Model</th>
                <th>Framework</th>
                <th>Input</th>
                <th>Params</th>
                <th>ONNX (MB)</th>
                <th>Akurasi uji</th>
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
        </div>
      </section>}
    </main>
  )
}
