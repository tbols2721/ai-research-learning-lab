#!/usr/bin/env bash
# Launch a disposable lab container with access only to this project and GPU devices.
set -euo pipefail
cd -- "$(dirname -- "$0")"
image="${SPARK_IMAGE:-nvcr.io/nvidia/pytorch:25.11-py3}"
if ! command -v docker >/dev/null; then
    echo 'Docker is unavailable. See README.md for the CPU path.' >&2
    exit 1
fi
if [[ $# -eq 0 ]]; then set -- /bin/bash; fi
flags=()
if [[ -t 0 && -t 1 ]]; then flags+=(-it); fi
docker run --rm "${flags[@]}" --gpus all --shm-size=2g \
    --ulimit memlock=-1 --ulimit stack=67108864 \
    --user "$(id -u):$(id -g)" -e HOME=/tmp -e MPLBACKEND=Agg \
    -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 \
    --mount "type=bind,source=$PWD,target=/lab" --workdir /lab \
    --entrypoint /usr/bin/env "$image" "$@"
