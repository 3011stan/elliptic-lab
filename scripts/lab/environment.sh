#!/usr/bin/env bash
# Instala o ambiente Python a partir do lock. Rode da raiz do repositório, dentro de `nix develop`.
set -euo pipefail
cd "$(dirname "$0")/../.."
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/.uv-cache}"
export UV_PYTHON_DOWNLOADS=never
case "${ELAB_NIX_SYSTEM:-}" in
  x86_64-linux) env_dir=.venv-lab; lock=requirements/lab-cuda.lock ;;
  aarch64-darwin) env_dir=.venv; lock=requirements/mac-cpu.lock ;;
  *) echo 'Entre primeiro no ambiente com nix develop.' >&2; exit 2 ;;
esac
[[ -d "$env_dir" ]] || uv venv --python "$(command -v python3.11)" "$env_dir"
uv pip sync --python "$env_dir/bin/python" --require-hashes --no-build "$lock"
if [[ "$ELAB_NIX_SYSTEM" == x86_64-linux ]]; then
  uv pip install --python "$env_dir/bin/python" --no-deps --no-build-isolation --editable .
else
  uv pip install --python "$env_dir/bin/python" --no-deps --editable .
fi
uv pip check --python "$env_dir/bin/python"
