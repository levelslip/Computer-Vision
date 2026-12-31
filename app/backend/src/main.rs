use std::{
    collections::HashMap,
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};

use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Multipart, Query, State},
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use image::{DynamicImage, imageops::FilterType};
#[cfg(feature = "coreml")]
use ort::ep::CoreML;
use ort::{session::Session, value::Tensor};
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;
use tower_http::{cors::CorsLayer, services::ServeDir};

#[derive(Debug, Clone, Deserialize, Serialize)]
struct ModelMeta {
    id: String,
    name: String,
    method: String,
    framework: String,
    onnx_file: String,
    onnx_size_mb: f64,
    total_params: u64,
    input_size: u32,
    layout: String,
    preprocess: String,
    output_type: String,
    max_onnx_diff: f64,
    train_time_s: f64,
    test_loss: f64,
    test_acc: f64,
    macro_precision: f64,
    macro_recall: f64,
    macro_f1: f64,
}

#[derive(Debug, Clone, Deserialize)]
struct ModelsManifest {
    classes: Vec<String>,
    seed: u32,
    models: Vec<ModelMeta>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
struct TestSample {
    id: usize,
    class: String,
    label_idx: usize,
    rel_path: String,
}

#[derive(Debug, Serialize)]
struct TestSampleDto {
    id: usize,
    class: String,
    url: String,
}

#[derive(Debug, Serialize)]
struct ModelsResponse {
    classes: Vec<String>,
    seed: u32,
    test_count: usize,
    models: Vec<ModelMeta>,
}

#[derive(Debug, Serialize)]
struct ProbItem {
    class: String,
    prob: f32,
}

#[derive(Debug, Serialize)]
struct PredictionResult {
    model_id: String,
    model_name: String,
    framework: String,
    predicted_class: String,
    confidence: f32,
    is_correct: Option<bool>,
    latency_ms: f64,
    probabilities: Vec<ProbItem>,
}

#[derive(Debug, Serialize)]
struct CompareResponse {
    ground_truth: Option<String>,
    image_source: String,
    results: Vec<PredictionResult>,
}

#[derive(Debug, Deserialize)]
struct SampleQuery {
    class: Option<String>,
}

struct LoadedModel {
    meta: ModelMeta,
    session: Mutex<Session>,
    input_name: String,
}

struct AppState {
    classes: Vec<String>,
    seed: u32,
    models_order: Vec<String>,
    models: HashMap<String, LoadedModel>,
    test_samples: Vec<TestSample>,
    dataset_root: PathBuf,
}

struct ApiError(StatusCode, String);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.0, Json(serde_json::json!({ "error": self.1 }))).into_response()
    }
}

fn load_models(models_dir: &Path, manifest: &ModelsManifest) -> HashMap<String, LoadedModel> {
    let env = ort::init()
        .with_name("flowers299")
        .build()
        .expect("ort environment");
    let mut map = HashMap::new();
    for meta in &manifest.models {
        let model_path = models_dir.join(&meta.onnx_file);
        #[cfg(feature = "coreml")]
        let session = {
            let coreml_session = Session::builder(&env)
                .expect("ort session builder")
                .with_execution_providers([CoreML::default().build()])
                .ok()
                .and_then(|mut b| b.commit_from_file(&model_path).ok());
            coreml_session.unwrap_or_else(|| {
                eprintln!("[warn] {} CoreML unavailable, using CPU", meta.id);
                Session::builder(&env)
                    .expect("ort cpu builder")
                    .commit_from_file(&model_path)
                    .unwrap_or_else(|err| panic!("failed to load {}: {err}", model_path.display()))
            })
        };
        #[cfg(not(feature = "coreml"))]
        let session = Session::builder(&env)
            .expect("ort cpu builder")
            .commit_from_file(&model_path)
            .unwrap_or_else(|err| panic!("failed to load {}: {err}", model_path.display()));
        let input_name = session.inputs()[0].name().to_string();
        println!(
            "[loaded] {} ({:.2} MB, input={input_name})",
            meta.id, meta.onnx_size_mb
        );
        map.insert(
            meta.id.clone(),
            LoadedModel {
                meta: meta.clone(),
                session: Mutex::new(session),
                input_name,
            },
        );
    }
    map
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|v| (v - max_v).exp()).collect();
    let sum: f32 = exps.iter().sum();
    if sum <= 0.0 {
        return vec![0.0; logits.len()];
    }
    exps.into_iter().map(|v| v / sum).collect()
}

fn preprocess_image(img: &DynamicImage, meta: &ModelMeta) -> (Vec<usize>, Vec<f32>) {
    let sz = meta.input_size;
    let resized = img.resize_exact(sz, sz, FilterType::Triangle).to_rgb8();
    let side = sz as usize;
    let raw = resized.as_raw();
    let is_vit = meta.preprocess == "vit_05";

    if meta.layout == "NCHW" {
        let plane = side * side;
        let mut data = vec![0.0_f32; 3 * plane];
        for i in 0..plane {
            let r = raw[i * 3] as f32 / 255.0;
            let g = raw[i * 3 + 1] as f32 / 255.0;
            let b = raw[i * 3 + 2] as f32 / 255.0;
            data[i] = if is_vit { (r - 0.5) / 0.5 } else { r };
            data[plane + i] = if is_vit { (g - 0.5) / 0.5 } else { g };
            data[2 * plane + i] = if is_vit { (b - 0.5) / 0.5 } else { b };
        }
        (vec![1, 3, side, side], data)
    } else {
        let mut data = Vec::with_capacity(side * side * 3);
        for &px in raw {
            let v = px as f32 / 255.0;
            data.push(if is_vit { (v - 0.5) / 0.5 } else { v });
        }
        (vec![1, side, side, 3], data)
    }
}

async fn run_one_model(
    model: &LoadedModel,
    classes: &[String],
    img: &DynamicImage,
    ground_truth: Option<&str>,
) -> Result<PredictionResult, ApiError> {
    let t0 = Instant::now();
    let (shape, data) = preprocess_image(img, &model.meta);
    let tensor = Tensor::from_array((shape, data))
        .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, format!("tensor error: {e}")))?;

    let raw_out: Vec<f32> = {
        let mut sess = model.session.lock().await;
        let outputs = sess
            .run(ort::inputs![model.input_name.as_str() => tensor])
            .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, format!("inference error: {e}")))?;
        let (_, slice) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, format!("output error: {e}")))?;
        slice.to_vec()
    };
    let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let probs = if model.meta.output_type == "logits" {
        softmax(&raw_out)
    } else {
        raw_out
    };
    let (best_idx, &best_prob) = probs
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .ok_or_else(|| ApiError(StatusCode::INTERNAL_SERVER_ERROR, "empty prediction".into()))?;
    let predicted_class = classes
        .get(best_idx)
        .cloned()
        .unwrap_or_else(|| format!("class_{best_idx}"));

    let mut probabilities: Vec<ProbItem> = classes
        .iter()
        .enumerate()
        .map(|(i, c)| ProbItem {
            class: c.clone(),
            prob: probs.get(i).copied().unwrap_or(0.0),
        })
        .collect();
    probabilities.sort_by(|a, b| b.prob.total_cmp(&a.prob));

    Ok(PredictionResult {
        model_id: model.meta.id.clone(),
        model_name: model.meta.name.clone(),
        framework: model.meta.framework.clone(),
        predicted_class: predicted_class.clone(),
        confidence: best_prob,
        is_correct: ground_truth.map(|gt| gt == predicted_class),
        latency_ms: (latency_ms * 100.0).round() / 100.0,
        probabilities,
    })
}

async fn get_models(State(state): State<Arc<AppState>>) -> Json<ModelsResponse> {
    let models = state
        .models_order
        .iter()
        .filter_map(|id| state.models.get(id).map(|m| m.meta.clone()))
        .collect();
    Json(ModelsResponse {
        classes: state.classes.clone(),
        seed: state.seed,
        test_count: state.test_samples.len(),
        models,
    })
}

async fn get_test_samples(
    State(state): State<Arc<AppState>>,
    Query(q): Query<SampleQuery>,
) -> Json<Vec<TestSampleDto>> {
    let list = state
        .test_samples
        .iter()
        .filter(|s| q.class.as_deref().is_none_or(|c| c == "all" || s.class == c))
        .map(|s| TestSampleDto {
            id: s.id,
            class: s.class.clone(),
            url: format!("/test-images/{}", s.rel_path),
        })
        .collect();
    Json(list)
}

async fn compare_models(
    State(state): State<Arc<AppState>>,
    mut multipart: Multipart,
) -> Result<Json<CompareResponse>, ApiError> {
    let mut all_models = false;
    let mut model_a = String::from("exp6_mobilenetv2_ft");
    let mut model_b = String::from("exp7_vit");
    let mut test_id: Option<usize> = None;
    let mut ground_truth: Option<String> = None;
    let mut image_bytes: Option<Vec<u8>> = None;

    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| ApiError(StatusCode::BAD_REQUEST, format!("invalid multipart: {e}")))?
    {
        let name = field.name().unwrap_or_default().to_string();
        match name.as_str() {
            "all_models" => all_models = field.text().await.unwrap_or_default() == "true",
            "model_a" => {
                model_a = field.text().await.unwrap_or_default().trim().to_string();
            }
            "model_b" => {
                model_b = field.text().await.unwrap_or_default().trim().to_string();
            }
            "test_id" => {
                let t = field.text().await.unwrap_or_default();
                if !t.trim().is_empty() {
                    test_id = Some(
                        t.trim()
                            .parse::<usize>()
                            .map_err(|_| ApiError(StatusCode::BAD_REQUEST, "invalid test_id".into()))?,
                    );
                }
            }
            "ground_truth" => {
                let gt = field.text().await.unwrap_or_default().trim().to_string();
                if !gt.is_empty() {
                    ground_truth = Some(gt);
                }
            }
            "image" => {
                let bytes = field
                    .bytes()
                    .await
                    .map_err(|e| ApiError(StatusCode::BAD_REQUEST, format!("image read error: {e}")))?;
                if !bytes.is_empty() {
                    image_bytes = Some(bytes.to_vec());
                }
            }
            _ => {}
        }
    }

    let (img, resolved_gt, source) = if let Some(bytes) = image_bytes {
        let decoded = image::load_from_memory(&bytes)
            .map_err(|e| ApiError(StatusCode::BAD_REQUEST, format!("invalid image: {e}")))?;
        (decoded, ground_truth, "upload_or_webcam".to_string())
    } else if let Some(tid) = test_id {
        let sample = state
            .test_samples
            .iter()
            .find(|s| s.id == tid)
            .ok_or_else(|| ApiError(StatusCode::NOT_FOUND, format!("test sample {tid} not found")))?;
        let full_path = state.dataset_root.join(&sample.rel_path);
        let decoded = image::open(&full_path)
            .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, format!("cannot open sample: {e}")))?;
        (decoded, Some(sample.class.clone()), "test_set".to_string())
    } else {
        return Err(ApiError(
            StatusCode::BAD_REQUEST,
            "provide either image file or test_id".into(),
        ));
    };

    if let Some(gt) = resolved_gt.as_deref()
        && !state.classes.iter().any(|c| c == gt)
    {
        return Err(ApiError(
            StatusCode::BAD_REQUEST,
            format!("unknown ground_truth class: {gt}"),
        ));
    }

    let pair = [model_a, model_b];
    let ids = if all_models { state.models_order.as_slice() } else { &pair };
    let mut results = Vec::with_capacity(ids.len());
    for id in ids {
        let model = state.models.get(id)
            .ok_or_else(|| ApiError(StatusCode::BAD_REQUEST, format!("unknown model: {id}")))?;
        results.push(run_one_model(model, &state.classes, &img, resolved_gt.as_deref()).await?);
    }
    Ok(Json(CompareResponse {
        ground_truth: resolved_gt,
        image_source: source,
        results,
    }))
}

#[tokio::main]
async fn main() {
    let models_dir = PathBuf::from("models");
    let dataset_root = PathBuf::from("Flowers299");
    let frontend_dist = PathBuf::from("app/frontend/dist");

    let manifest_raw = std::fs::read_to_string(models_dir.join("models_manifest.json"))
        .expect("missing models/models_manifest.json — run scripts/export_models.py first");
    let manifest: ModelsManifest =
        serde_json::from_str(&manifest_raw).expect("invalid models_manifest.json");

    let samples_raw = std::fs::read_to_string(models_dir.join("test_manifest.json"))
        .expect("missing models/test_manifest.json");
    let test_samples: Vec<TestSample> =
        serde_json::from_str(&samples_raw).expect("invalid test_manifest.json");

    let models_order = manifest.models.iter().map(|m| m.id.clone()).collect();
    let models = load_models(&models_dir, &manifest);

    let state = Arc::new(AppState {
        classes: manifest.classes,
        seed: manifest.seed,
        models_order,
        models,
        test_samples,
        dataset_root: dataset_root.clone(),
    });

    let host: std::net::IpAddr = std::env::var("HOST")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| std::net::IpAddr::from([127, 0, 0, 1]));
    let port: u16 = std::env::var("PORT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8080);
    let addr = SocketAddr::from((host, port));

    let app = Router::new()
        .route("/api/health", get(|| async { "ok" }))
        .route("/api/models", get(get_models))
        .route("/api/test-samples", get(get_test_samples))
        .route("/api/compare", post(compare_models))
        .nest_service("/test-images", ServeDir::new(dataset_root))
        .fallback_service(
            ServeDir::new(frontend_dist).append_index_html_on_directories(true),
        )
        .layer(DefaultBodyLimit::max(15 * 1024 * 1024))
        .layer(CorsLayer::permissive())
        .with_state(state);

    println!("Flowers299 CV server listening at http://{addr}");
    let listener = tokio::net::TcpListener::bind(addr)
        .await
        .expect("failed to bind address");
    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await
        .expect("server error");
}
