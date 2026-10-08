"""Todo arquivo .py de src/ e tests/ está versionado (um .gitignore amplo já escondeu src/elab/data/)."""
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_every_source_file_is_tracked():
    result = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--others", "--ignored", "--exclude-standard", "src", "tests"],
                            capture_output=True, text=True)
    if result.returncode != 0:
        pytest.skip("fora de um repositório git")
    ignored = [p for p in result.stdout.splitlines() if p.endswith(".py")]
    assert not ignored, f"arquivos de código ignorados pelo git: {ignored}"
