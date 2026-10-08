"""Nenhum arquivo versionável pode conter IPs privados/públicos de máquinas ou hostnames do lab."""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IPV4 = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])")
SKIP_SUFFIX = {".lock", ".npz", ".pt", ".png", ".pdf"}


def _files():
    out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--cached", "--others", "--exclude-standard"],
                         capture_output=True, text=True).stdout.split()
    return [ROOT / f for f in out if Path(f).suffix not in SKIP_SUFFIX]


def find_ips(text: str) -> list[str]:
    hits = []
    for match in IPV4.findall(text):
        parts = [int(p) for p in match.split(".")]
        if all(p <= 255 for p in parts):
            hits.append(match)
    return hits


def test_no_ip_addresses():
    offenders = {}
    for path in _files():
        try:
            hits = find_ips(path.read_text(errors="ignore"))
        except (IsADirectoryError, FileNotFoundError):
            continue
        if hits:
            offenders[str(path.relative_to(ROOT))] = hits[:3]
    assert not offenders, f"IPs encontrados: {offenders}"
