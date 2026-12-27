# syntax=docker/dockerfile:1
FROM node:22-slim AS frontend
WORKDIR /src
COPY package.json package-lock.json ./
COPY packages/typescript-client/package.json packages/typescript-client/
COPY frontend/package.json frontend/
RUN npm ci --ignore-scripts
COPY packages packages
COPY frontend frontend
RUN npm run build

FROM python:3.12-slim AS wheel
WORKDIR /src
RUN pip install --no-cache-dir build
COPY pyproject.toml README.md LICENSE ./
COPY scripts scripts
COPY src src
COPY --from=frontend /src/src/streamlens/server/static src/streamlens/server/static
RUN python -m build --wheel --outdir /dist

FROM python:3.12-slim
RUN useradd --create-home --uid 10001 lens && install -d -o lens -g lens /data /app
COPY --from=wheel /dist /tmp/dist
RUN pip install --no-cache-dir "$(ls /tmp/dist/*.whl)[ui]" && rm -rf /tmp/dist
USER lens
WORKDIR /app
ENV STREAMLENS_HOME=/data STREAMLENS_HOST=0.0.0.0 STREAMLENS_ALLOW_PUBLIC=true \
    PYTHONUNBUFFERED=1
VOLUME /data
EXPOSE 7860
HEALTHCHECK --interval=15s --timeout=3s --start-period=10s CMD \
    ["python", "-c", "import urllib.request as r; r.urlopen('http://127.0.0.1:7860/api/health', timeout=2)"]
ENTRYPOINT ["streamlens"]
CMD ["demo", "--no-browser"]
