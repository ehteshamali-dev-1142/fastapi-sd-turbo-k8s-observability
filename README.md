# Text-to-Image MLOps Service

FastAPI inference service (`stabilityai/sd-turbo`) with Docker, Kubernetes manifests, GitHub Actions CI, and OpenTelemetry / Prometheus / Grafana monitoring.

## Architecture & Current Status
- **API & Telemetry:** `src/api.py` (FastAPI + OTel metrics)
- **Kubernetes:** `k8/deployment-v1.yaml` (CPU cold-start hits startup-probe restarts; full logs in `docs/k8s-logs.txt`)
- **Monitoring:** `docker-compose.yml`, `monitoring/prometheus.yml`, `monitoring/otel-collector-config.yaml`

## Proof & Screenshots
![Generated Sample](docs/sample-output.png)
![Prometheus Targets](docs/prometheus.png)
![Grafana Home](docs/grafana.png)
