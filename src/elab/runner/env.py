"""Identidade da máquina e do código. Nunca registra IP nem hostname (só rótulo e especificação)."""

from __future__ import annotations

import os
import platform
import subprocess
from pathlib import Path

import torch


def machine() -> dict:
    label = os.environ.get("ELAB_MACHINE", "local")
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    vram = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1) if gpu else None
    cpu = platform.processor() or platform.machine()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    else:
        try:
            cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip() or cpu
        except OSError:
            pass
    ram = None
    try:
        ram = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (ValueError, OSError):
        pass
    return {"label": label, "spec": {"gpu": gpu, "vram_gib": vram, "cpu": cpu, "ram_gib": ram,
                                     "torch": torch.__version__, "cuda": torch.version.cuda}}


def git_revision(repo: Path) -> dict:
    def run(*args):
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True).stdout.strip()
    commit = run("rev-parse", "HEAD") or None
    dirty = bool(run("status", "--porcelain", "--untracked-files=no", "--", "src", "experiments"))
    return {"commit": commit, "dirty": dirty}


def device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA solicitado mas indisponível")
    return torch.device(requested)


def code_changed_since(repo: Path, commit: str) -> bool:
    """True se src/, experiments/ ou requirements/ mudaram entre `commit` e HEAD."""
    result = subprocess.run(["git", "-C", str(repo), "diff", "--quiet", commit, "HEAD", "--", "src", "experiments", "requirements"])
    return result.returncode != 0
