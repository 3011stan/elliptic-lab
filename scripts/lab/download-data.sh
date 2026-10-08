#!/usr/bin/env bash
# Baixa os 3 CSVs do Elliptic++ usados pelo S003 (pasta pública do Google Drive) e confere o SHA-256.
# Uso, dentro de `nix develop`: bash scripts/lab/download-data.sh [destino]   (padrão: data/elliptic-plus-plus/raw)
set -euo pipefail
cd "$(dirname "$0")/../.."
dest="${1:-data/elliptic-plus-plus/raw}"
mkdir -p "$dest"

# arquivo  id-no-drive  sha256 (o mesmo do manifest do prepare; digest cd346fb48490f6d0)
files=(
  "txs_features.csv 19q09IFhfkOOBOXvn_dKhWjILJtjCcsjc 2db326ec8ddb68f1d810c1834e1ff62e0a8300378f0984a1e3b2ca82a439821b"
  "txs_classes.csv 1DiBxn8TXdbJqoSw58pYUeaqO3oOKhuQO 013a11742969071a906878ded0319571df0657f9b7133e5c6cdb36217bf0d240"
  "txs_edgelist.csv 1Q2yG_CIDvfdGP-fKVPSw979EYgQukjz5 a35053ba68a98e4382cae2ba65b9d9e36b23b6439e02dff084971b1b72a5156e"
)

sha() { if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }

for entry in "${files[@]}"; do
  read -r name id expected <<<"$entry"
  path="$dest/$name"
  if [[ -f "$path" && "$(sha "$path")" == "$expected" ]]; then
    echo "ok (já existe): $path"
    continue
  fi
  echo "baixando $name ..."
  uvx --quiet --from gdown==5.2.0 gdown --quiet "$id" -O "$path.part"
  actual="$(sha "$path.part")"
  if [[ "$actual" != "$expected" ]]; then
    echo "SHA-256 inesperado para $name: $actual (esperado $expected)" >&2
    exit 1
  fi
  mv "$path.part" "$path"
  echo "ok: $path"
done

echo
echo "export ELAB_DATA_ROOT=$(cd "$dest" && pwd)"
