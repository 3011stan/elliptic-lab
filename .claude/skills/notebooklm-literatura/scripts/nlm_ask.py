#!/usr/bin/env python3
"""Consulta um notebook do NotebookLM com fidelidade à fonte e grava a resposta com os trechos citados.

Usa a CLI `notebooklm` (notebooklm-py >= 0.8.4). Garantias:
- acrescenta à pergunta a instrução de responder só pela fonte e escrever "não relatado";
- nunca usa `--new`, que apaga a conversa do servidor;
- impede duas consultas ao mesmo tempo com um lock exclusivo;
- só grava fora do git (caminho ignorado pelo git ou fora do repositório);
- gera `<out>.json` (bruto) e `<out>.md` (resposta + tabela de trechos citados + alertas).

Só usa a biblioteca padrão. O binário pode ser trocado por `NLM_BIN` (usado nos testes).
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
from pathlib import Path

GUARD = (
    "Responda SOMENTE com base nas fontes selecionadas. Para cada afirmação, cite a fonte "
    "e, quando possível, a seção, a tabela ou a página. Se as fontes não tratam de um item, "
    'escreva "não relatado" e não complete com conhecimento geral ou inferência.\n\n'
)
LOCK_PATH = Path(os.environ.get("NLM_LOCK", Path.home() / ".notebooklm" / "ask.lock"))
CITATION = re.compile(r"\[(\d+(?:\s*[,\-–]\s*\d+)*)\]")


class NlmError(RuntimeError):
    pass


def build_prompt(question: str, guard: bool = True) -> str:
    return (GUARD + question) if guard else question


def build_command(binary: str, notebook: str, prompt_file: Path, sources: list[str],
                  conversation_id: str | None) -> list[str]:
    cmd = [binary, "ask", "-n", notebook, "--prompt-file", str(prompt_file), "--json"]
    for src in sources:
        cmd += ["-s", src]
    if conversation_id:
        cmd += ["-c", conversation_id]
    assert "--new" not in cmd
    return cmd


def parse_cli_output(stdout: str) -> dict:
    """A CLI pode imprimir logs antes do JSON; o JSON começa na primeira linha que abre com '{'."""
    lines = stdout.splitlines()
    for i, line in enumerate(lines):
        if line.lstrip().startswith("{"):
            try:
                data = json.loads("\n".join(lines[i:]))
            except json.JSONDecodeError as exc:
                raise NlmError(f"JSON inválido na saída da CLI: {exc}") from exc
            if "answer" not in data:
                raise NlmError("a saída da CLI não tem o campo 'answer'")
            return data
    raise NlmError("a saída da CLI não contém JSON; confira login e versão (notebooklm --version >= 0.8.4)")


def cited_numbers(answer: str) -> set[int]:
    nums: set[int] = set()
    for group in CITATION.findall(answer):
        for part in re.split(r"\s*,\s*", group):
            bounds = re.split(r"\s*[\-–]\s*", part)
            if len(bounds) == 2:
                lo, hi = int(bounds[0]), int(bounds[1])
                nums.update(range(lo, hi + 1))
            else:
                nums.add(int(bounds[0]))
    return nums


def check_answer(data: dict) -> list[str]:
    """Alertas para o agente conferir antes de usar a resposta."""
    answer = data.get("answer", "")
    refs = {r.get("citation_number") for r in data.get("references", [])}
    used = cited_numbers(answer)
    warnings = []
    if not used:
        warnings.append("A resposta não tem nenhuma citação [n]: trate tudo como não verificado.")
    missing = sorted(n for n in used if n not in refs)
    if missing:
        warnings.append(f"Citações sem trecho correspondente: {missing}. Confira no PDF.")
    if re.search(r"n[ãa]o relatad|not reported", answer, re.IGNORECASE):
        warnings.append('A resposta declara itens "não relatados": registre como omissão da fonte.')
    return warnings


def render_markdown(question: str, data: dict, sources: list[str]) -> str:
    out = ["# Consulta NotebookLM", ""]
    if sources:
        out += [f"Fontes selecionadas: {', '.join(f'`{s[:8]}`' for s in sources)}", ""]
    out += ["## Pergunta", "", question.strip(), "", "## Resposta", "", data["answer"].strip(), ""]
    warnings = check_answer(data)
    if warnings:
        out += ["## Alertas", ""] + [f"- {w}" for w in warnings] + [""]
    out += ["## Trechos citados", "", "| [n] | fonte | trecho |", "|---|---|---|"]
    for ref in sorted(data.get("references", []), key=lambda r: r.get("citation_number", 0)):
        text = " ".join(str(ref.get("cited_text", "")).split()).replace("|", "\\|")
        out.append(f"| {ref.get('citation_number')} | `{str(ref.get('source_id', ''))[:8]}` | {text} |")
    out.append("")
    return "\n".join(out)


def is_safe_output(path: Path) -> bool:
    """True se o caminho está fora de um repositório git ou é ignorado pelo git."""
    parent = path.resolve().parent
    parent.mkdir(parents=True, exist_ok=True)
    top = subprocess.run(["git", "-C", str(parent), "rev-parse", "--show-toplevel"],
                         capture_output=True, text=True)
    if top.returncode != 0:
        return True
    ignored = subprocess.run(["git", "-C", top.stdout.strip(), "check-ignore", "-q", str(path.resolve())])
    return ignored.returncode == 0


def ask(notebook: str, prompt_file: Path, out: Path, sources: list[str] | None = None,
        conversation_id: str | None = None, guard: bool = True, timeout: int = 600) -> tuple[Path, list[str]]:
    sources = sources or []
    if not is_safe_output(out):
        raise NlmError(f"{out} seria versionado pelo git; use notes-local/ (ignorado) ou um caminho fora do repositório")
    question = prompt_file.read_text(encoding="utf-8")
    full_prompt = out.with_suffix(".prompt.txt")
    full_prompt.write_text(build_prompt(question, guard), encoding="utf-8")
    binary = os.environ.get("NLM_BIN", "notebooklm")
    cmd = build_command(binary, notebook, full_prompt, sources, conversation_id)

    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOCK_PATH, "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise NlmError("outra consulta ao NotebookLM está em andamento; não rode em paralelo") from exc
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise NlmError(f"a CLI falhou ({proc.returncode}): {proc.stderr.strip()[-500:]}")
    data = parse_cli_output(proc.stdout)

    out.with_suffix(".json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    md = out.with_suffix(".md")
    md.write_text(render_markdown(question, data, sources), encoding="utf-8")
    return md, check_answer(data)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("-n", "--notebook", default=os.environ.get("NOTEBOOKLM_NOTEBOOK"),
                   help="ID do notebook (padrão: $NOTEBOOKLM_NOTEBOOK)")
    p.add_argument("-s", "--source", action="append", default=[], help="ID de fonte (repetível)")
    p.add_argument("-c", "--conversation-id", help="continuar uma conversa específica")
    p.add_argument("--prompt-file", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="prefixo de saída, sem extensão")
    p.add_argument("--no-guard", action="store_true", help="não acrescentar a instrução de fidelidade à fonte")
    p.add_argument("--timeout", type=int, default=600)
    args = p.parse_args(argv)
    if not args.notebook:
        p.error("informe -n ou defina NOTEBOOKLM_NOTEBOOK")
    try:
        md, warnings = ask(args.notebook, args.prompt_file, args.out, args.source,
                           args.conversation_id, not args.no_guard, args.timeout)
    except (NlmError, subprocess.TimeoutExpired) as exc:
        print(f"erro: {exc}", file=sys.stderr)
        return 1
    print(md)
    for w in warnings:
        print(f"alerta: {w}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
