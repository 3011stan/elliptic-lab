"""Testes do script da skill notebooklm-literatura, com uma CLI falsa (sem rede)."""
import importlib.util
import json
import stat
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# No repositório o script fica em .claude/skills/...; no .zip da skill, tests/ fica ao lado de scripts/.
SCRIPT = next(p for p in (ROOT / ".claude/skills/notebooklm-literatura/scripts/nlm_ask.py",
                          ROOT / "scripts/nlm_ask.py") if p.exists())
spec = importlib.util.spec_from_file_location("nlm_ask", SCRIPT)
nlm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nlm)

ANSWER = {
    "answer": "O artigo usa lambda = 0,1 [1] e k = 15 [2]. O tau é não relatado [3].",
    "references": [
        {"citation_number": 1, "source_id": "aaaaaaaa-1", "cited_text": "we set λ = 0.1 on Elliptic"},
        {"citation_number": 2, "source_id": "aaaaaaaa-1", "cited_text": "k = 15 | best"},
    ],
}


def test_parse_skips_log_lines():
    out = "INFO auth ok\nWARN slow\n" + json.dumps(ANSWER)
    assert nlm.parse_cli_output(out)["answer"].startswith("O artigo")


def test_parse_without_json_fails():
    with pytest.raises(nlm.NlmError):
        nlm.parse_cli_output("Error: missing cookie __Secure-1PSIDTS")


def test_cited_numbers_ranges_and_lists():
    assert nlm.cited_numbers("a [1] b [2, 4] c [5-7]") == {1, 2, 4, 5, 6, 7}


def test_check_flags_missing_reference_and_not_reported():
    warnings = nlm.check_answer(ANSWER)
    assert any("[3]" in w for w in warnings)
    assert any("não relatados" in w for w in warnings)


def test_check_flags_answer_without_citations():
    assert any("nenhuma citação" in w for w in nlm.check_answer({"answer": "texto", "references": []}))


def test_command_never_uses_new():
    cmd = nlm.build_command("notebooklm", "nb", Path("q.txt"), ["s1", "s2"], None)
    assert "--new" not in cmd
    assert "--json" in cmd
    assert cmd.count("-s") == 2


def test_guard_is_prepended():
    assert nlm.build_prompt("Pergunta?").startswith("Responda SOMENTE")
    assert nlm.build_prompt("Pergunta?", guard=False) == "Pergunta?"


def test_markdown_escapes_pipes_and_lists_citations():
    md = nlm.render_markdown("q", ANSWER, ["aaaaaaaa-1"])
    assert "k = 15 \\| best" in md
    assert "## Alertas" in md


def test_refuses_tracked_output():
    if not (ROOT / ".git").exists():
        pytest.skip("fora de um repositório git")
    assert not nlm.is_safe_output(ROOT / "docs" / "resposta")
    assert nlm.is_safe_output(ROOT / "notes-local" / "nlm" / "resposta")


def test_end_to_end_with_fake_cli(tmp_path, monkeypatch):
    fake = tmp_path / "fake-notebooklm"
    fake.write_text("#!/bin/sh\necho 'INFO ok'\ncat " + str(tmp_path / "ans.json") + "\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    (tmp_path / "ans.json").write_text(json.dumps(ANSWER))
    monkeypatch.setenv("NLM_BIN", str(fake))
    monkeypatch.setattr(nlm, "LOCK_PATH", tmp_path / "ask.lock")
    q = tmp_path / "q.txt"
    q.write_text("Qual o lambda do GCPAL?")
    md, warnings = nlm.ask("nb", q, tmp_path / "out" / "a01", sources=["aaaaaaaa-1"])
    assert md.exists()
    assert (tmp_path / "out" / "a01.json").exists()
    assert (tmp_path / "out" / "a01.prompt.txt").read_text().startswith("Responda SOMENTE")
    assert warnings
