# Instruções para agentes: elliptic-lab

## Regras permanentes

- **Impedimento ou desvio de escopo: pare e consulte o pesquisador.** Diga qual é a tarefa, a
  evidência, o impacto e a decisão necessária. Não contorne o problema nem mude escopo, protocolo
  ou critérios de aceite sem avisar. Não marque como concluído o que não foi verificado.
- **O desenho científico é `experiments/<estudo>/SPEC.md` + `matrix.yaml` + `config.yaml`.**
  Toda mudança neles exige uma nova decisão registrada em SPEC §7.
- **Rótulos de teste (passos 35–49) só são lidos por `elab evaluate`, uma única vez por execução.**
- **Nunca versione IPs, hostnames, credenciais ou dados.** As máquinas aparecem só como
  `lab-a/b/c` + especificação. O `tests/test_no_private_info.py` e o hook de pre-commit barram IPs.
- **Não versione nada sobre a avaliação de publicabilidade nem notas de literatura.** Isso fica no
  ai-memory (wiki local) ou em `notes-local/` (ignorado).
- Estudo ativo: **S003** (`experiments/s003/`). O hgcl-elliptic é só referência histórica.

## Mapa de leitura por tarefa (leia SÓ o necessário)

| Tarefa | Arquivos |
|---|---|
| Entender o estudo | `experiments/s003/SPEC.md` |
| Mudar a matriz ou hiperparâmetros | `experiments/s003/{matrix,config}.yaml` + SPEC §7 |
| Dados, normalização, ordem dos nós | `src/elab/data/prepare.py` |
| Orçamentos de rótulos | `src/elab/splits.py` |
| Perda, KNN, positivos, visões | `src/elab/methods/contrastive.py` |
| TxGCL, GCPAL, Inspection-L | `src/elab/methods/ssl.py` (+ `base.py` para os contratos) |
| Baselines tabulares, GNNs | `src/elab/methods/{tabular,supervised_gnn}.py` |
| Execução de uma célula | `src/elab/runner/execute.py` |
| Shards, máquinas, roteiro, git | `src/elab/runner/plan.py`, `docs/lab.md` |
| Robustez (H5) | `src/elab/robustness.py` |
| Avaliação e estatística | `src/elab/{evaluate,metrics,report,stats}.py` |
| Consultar a literatura primária (NotebookLM) | skill `.claude/skills/notebooklm-literatura/` + `docs/skill-notebooklm.md` |

## Comandos

```bash
elab prepare --data-root "$ELAB_DATA_ROOT"          # gera artifacts/prepared/<digest>
elab smoke                                          # mede tempos e projeta a matriz
elab plan --run-id s003-run-001                     # cria plan.json + RUNBOOK.md (shard → máquina)
elab status --run-id s003-run-001
elab runbook --run-id s003-run-001                  # comandos por máquina, na ordem
elab run --run-id s003-run-001 --shard 03
elab evaluate --run-id s003-run-001                 # unseal único + métricas
elab report --run-id s003-run-001
python -m pytest -q                                 # inclui as invariantes test_inv_*
```
