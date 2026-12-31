# Stage 1: Build Vite + React frontend
FROM oven/bun:1.4-slim AS frontend
WORKDIR /app/frontend
COPY app/frontend/package.json app/frontend/bun.lock ./
RUN bun install --frozen-lockfile
COPY app/frontend/ ./
RUN bun run build

# Stage 2: Build Rust Axum + ONNX Runtime (CPU) backend
FROM rust:bookworm AS backend
WORKDIR /app/backend
COPY app/backend/Cargo.toml app/backend/Cargo.lock ./
COPY app/backend/src ./src
RUN cargo build --release --no-default-features

# Stage 3: Minimal runtime image for Hugging Face Spaces (port 7860, UID 1000)
FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates libstdc++6 libgcc-s1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1000 user

WORKDIR /home/user/app
COPY --chown=user:user --from=backend /app/backend/target/release/flowers-cv-backend ./flowers-cv-backend
COPY --chown=user:user --from=frontend /app/frontend/dist ./app/frontend/dist
COPY --chown=user:user models ./models
COPY --chown=user:user Flowers299 ./Flowers299

USER user
ENV HOST=0.0.0.0
ENV PORT=7860
EXPOSE 7860

CMD ["./flowers-cv-backend"]
