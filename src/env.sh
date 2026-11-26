# Source before a GPU job. Optional: a .env in the repo root may define HF_TOKEN and NTFY_TOPIC.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
set -a; [ -f "$ROOT/.env" ] && . "$ROOT/.env"; set +a
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-16} MKL_NUM_THREADS=${MKL_NUM_THREADS:-16} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
