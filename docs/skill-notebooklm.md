# Skill de agente: NotebookLM como base de literatura primária

**Código:** `.claude/skills/notebooklm-literatura/`

| Arquivo | Conteúdo |
|---|---|
| `SKILL.md` | Instruções da skill, no padrão aberto Agent Skills |
| `templates/` | Modelos de pergunta: fichamento, fidelidade, checagem de afirmações e lacuna |
| `scripts/nlm_ask.py` | Consulta com proteções: fidelidade à fonte, lock, saída fora do git, trechos citados |
| `tests/test_skill_nlm_ask.py` | 10 testes com uma CLI falsa, sem rede |

A skill é carregada pelo Claude Code quando a tarefa envolve a literatura do
estudo. A CLI usada é a [notebooklm-py](https://pypi.org/project/notebooklm-py/)
0.8.4, instalada como ferramenta (`uv tool install`).

## 1. O problema

As decisões de desenho do S003 dependiam do que artigos específicos dizem:
- os hiperparâmetros do GCPAL no Elliptic;
- a corrupção e a arquitetura do Inspection-L;
- o split temporal de cada trabalho;
- quais trabalhos usam random forest como baseline.

Um agente de código que responde de memória sobre esses pontos erra de duas
formas:
- **inventa um valor plausível;**
- **mistura artigos parecidos.**

Ler cada PDF a cada dúvida, por outro lado, não escala. Foram dezenas de perguntas
por estudo.

## 2. A solução

Um notebook do NotebookLM com **só os PDFs primários** do estudo, consultado pelo
agente através da CLI. O NotebookLM é o instrumento de busca: ele acha e cita o
trecho. O agente confere o trecho, e a decisão cita o artigo, nunca o NotebookLM.

A skill organiza esse uso em 5 passos:
1. pergunta escrita em arquivo, a partir de um modelo;
2. consulta pelo script, de preferência a uma fonte por vez;
3. conferência do trecho citado;
4. classificação de cada item: confirmado, não relatado ou contradito;
5. registro da decisão em SPEC §7.

O `SKILL.md` também diz quando **parar e perguntar** ao pesquisador.

## 3. Como foi usada na pesquisa

| Momento | Uso | Efeito verificável no repositório |
|---|---|---|
| Desenho do S003 | Validação das decisões D04–D08 contra as fontes | D05 declara os valores que o GCPAL **não informa** (a fonte é omissa) |
| Revisão de fidelidade, antes de rodar | Comparação item a item do código com GCPAL e Inspection-L (modelo `fidelidade.txt`) | **D12** corrigiu a visão KNN do GCPAL (estava transposta), adotou λ = 0,1, k = 15 e mini-batch de 128 (§5.4.1, Fig. 2–3), trocou a LayerNorm do Inspection-L por BatchNorm no MLP interno (§4.1) e fixou o threshold em 0,5 como nas fontes |
| Escolha das épocas do MLP | "Alguma fonte usa 1000 épocas ou para pela perda?" (modelo `lacuna.txt`) | **D13** cita como precedente o Elliptic++ (500 épocas fixas) e registra que nenhuma fonte usa 1000 |
| Depois do S003 | Tentativa de derrubar cada candidata a problema de pesquisa (modelo `lacuna.txt`) | Fora do git, por regra do AGENTS.md (notas de literatura não são versionadas) |
| Texto do artigo | Uma ficha por artigo (`fichamento.txt`) e checagem de cada frase nossa contra a fonte (`checagem-de-afirmacoes.txt`) | Fora do git |
| Próximo estudo | Bateria de 20 perguntas numeradas, com resposta em JSON e referências | Fora do git |

As correções do D12 foram feitas **antes** de qualquer célula rodar. Sem elas, a
matriz de 290 células teria comparado o TxGCL com um GCPAL e um Inspection-L
diferentes dos publicados. O resultado foi um Inspection-L com F1 0,828 em 100%
dos rótulos, igual ao valor publicado (`results/s003/s003-run-003/report.md`).

## 4. O que deu errado e virou regra

Cada regra do `SKILL.md` veio de uma falha real:

| Falha observada | Regra na skill |
|---|---|
| O NotebookLM completava com inferência própria quando a fonte não tratava do ponto | O script acrescenta a instrução de fidelidade à fonte, e o modelo pede "não relatado" |
| Ele se contradisse entre consultas (o split do GCPAL) | Conferir o trecho citado; diante de conflito, parar e mostrar os dois trechos |
| Um notebook antigo tinha relatórios gerados e páginas web como fontes, que contaminavam as respostas | Só PDFs primários; nunca gerar relatórios nem importar "research" |
| `ask --new` apaga a conversa do servidor sem volta | O script nunca usa `--new` e isola contexto com `-s` ou `-c` |
| Por padrão, a CLI continua a última conversa do notebook, então consultas em paralelo compartilham o mesmo contexto | Lock exclusivo no script |
| Com a CLI 0.8.3, o erro de cookie persistia mesmo depois de refazer o login (o Google mudou o domínio) | Conferir `--version` ≥ 0.8.4 antes de pedir novo login |
| Risco de versionar notas de literatura | O script se recusa a gravar em caminho versionado pelo git |

Um exemplo de por que conferir o trecho: na consulta de teste desta entrega, sobre o λ do GCPAL, o trecho [1] devolvido era uma tabela sem relação com
a pergunta. O valor estava nos trechos [2] e [4]. Por isso a skill exige conferir o
trecho, e não só a resposta.

## 5. Como usar

```bash
uv tool install notebooklm-py      # uma vez; depois: notebooklm login
export NOTEBOOKLM_NOTEBOOK=<id>    # o ID fica fora do git
notebooklm source list -n "$NOTEBOOKLM_NOTEBOOK" --json
cp .claude/skills/notebooklm-literatura/templates/fidelidade.txt notes-local/nlm/q01.txt
python .claude/skills/notebooklm-literatura/scripts/nlm_ask.py \
  -s <source_id> --prompt-file notes-local/nlm/q01.txt --out notes-local/nlm/a01
python -m pytest -q tests/test_skill_nlm_ask.py
```

**Reprodutibilidade.** O que é reprodutível são os testes, com uma CLI falsa e sem
rede. As respostas do NotebookLM **não são determinísticas**: não há seed, e o
modelo por trás do serviço não tem versão exposta. Por isso a skill guarda cada
pergunta e resposta (`.prompt.txt`, `.json`, `.md`) e exige conferir o trecho
citado no PDF antes de usar um valor. Versões usadas: notebooklm-py 0.8.4, Python
3.11 e Claude Code com Claude Opus 5.5.

No Claude Code, a skill é acionada pelo contexto ("confira no artigo do GCPAL qual
é o k") ou pelo nome (`/notebooklm-literatura`).

## 6. Declaração de uso de IA

- **Ferramenta:** Claude Code (Anthropic), modelo Claude Opus 5.5 (`claude-opus-5-5`).
- **O que foi gerado:** o `SKILL.md`, os modelos, o script, os testes e este
  documento. Foram escritos a partir das regras e dos modelos de pergunta que o
  pesquisador e o agente usaram nas sessões do S003 e do estudo seguinte,
  guardados na memória do projeto (ai-memory) e em `notes-local/`.
- **Como foi verificado:**
  - 10 testes automatizados com uma CLI falsa;
  - uma consulta real ao notebook, que confirmou λ = 0,1 no GCPAL (§5.4.1, Fig. 2a),
    o mesmo valor adotado no D12;
  - a recusa de gravar em `docs/`, verificada manualmente;
  - a revisão do pesquisador.
