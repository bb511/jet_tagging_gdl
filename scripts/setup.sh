#!/bin/bash
# One-time project bootstrap: create the working directories and write .env.
# Nothing in the repository composes before this, since configs/paths/default.yaml
# reads ${oc.env:PROJECT_ROOT}. To keep the heavy directories on another
# filesystem, edit RES_DIR in .env afterwards and run scripts/symbolink.sh.
#
#   bash scripts/setup.sh
set -euo pipefail

cd "$(dirname "$0")/.."

# There is no checkpoints/: checkpoints live under each run's own output dir.
for folder in data logs results; do
    if [ -d "$folder" ]; then
        echo "Folder already exists: $folder"
    else
        mkdir -p "$folder"
        echo "Created folder: $folder"
    fi
done

# Never replace an existing .env: it may already point RES_DIR at a scratch
# filesystem, and the next run would write its checkpoints elsewhere.
env_file=".env"
if [ -e "$env_file" ]; then
    echo
    echo "$PWD/$env_file already exists - left untouched."
    echo "Delete it first if you want a fresh one."
    exit 0
fi

# mlflow 3 opens the file store of configs/logger/mlflow.yaml only with
# MLFLOW_ALLOW_FILE_STORE. HF_HUB_CACHE, read by huggingface_hub at import, holds the
# 3.1 GB record snapshot; point it at an existing hub cache to avoid a second download.
# The loader's normalised caches go to data/hf/nconst_<N>/ apart from it.
cat > "$env_file" << EOL
PROJECT_ROOT="."
RES_DIR="." # set to the desired location, then run scripts/symbolink.sh
DATA_DIR="\${RES_DIR}/data"
LOG_DIR="\${RES_DIR}/logs"
RESULTS_DIR="\${RES_DIR}/results"
HF_HUB_CACHE="\${RES_DIR}/data/hf_hub"
MLFLOW_ALLOW_FILE_STORE="true"
EOL

echo
echo ".env file created successfully at $PWD/$env_file"
