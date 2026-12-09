#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
exec ./train_curriculum.sh --resume "$@"
