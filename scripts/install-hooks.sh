#!/usr/bin/env bash
# Instala o hook de pre-commit que barra endereços IP nos arquivos em stage (portável: usa python3).
set -euo pipefail
cd "$(dirname "$0")/.."
cat > .git/hooks/pre-commit <<'HOOK'
#!/usr/bin/env bash
git diff --cached --name-only --diff-filter=ACM -z | python3 -c '
import re, sys
pat = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])")
bad = []
for name in sys.stdin.read().split("\0"):
    if not name or name.endswith((".lock", ".npz", ".pt", ".png", ".pdf")):
        continue
    try:
        text = open(name, errors="ignore").read()
    except OSError:
        continue
    for m in pat.findall(text):
        if all(int(p) <= 255 for p in m.split(".")):
            bad.append(f"{name}: {m}")
if bad:
    print("pre-commit: possível endereço IP. Commit bloqueado:\n  " + "\n  ".join(bad[:10]), file=sys.stderr)
    sys.exit(1)
'
HOOK
chmod +x .git/hooks/pre-commit
echo "hook instalado"
