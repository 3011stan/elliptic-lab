# S003 sob Design Science Research (DSR)

Este documento descreve o estudo S003 (TxGCL) segundo o processo de DSR de
Peffers et al. (2007). Ele não substitui o desenho científico. A fonte da verdade
continua sendo `experiments/s003/SPEC.md`, com `matrix.yaml` e `config.yaml`.
Aqui só ligamos cada atividade da DSR ao que já está no repositório.

> **Referências de método**
> - Peffers, K.; Tuunanen, T.; Rothenberger, M. A.; Chatterjee, S. (2007).
>   *A Design Science Research Methodology for Information Systems Research*.
>   Journal of Management Information Systems, 24(3), 45–77.
> - Hevner, A. R.; March, S. T.; Park, J.; Ram, S. (2004). *Design Science in
>   Information Systems Research*. MIS Quarterly, 28(1), 75–105.

## Visão geral

| Item | S003 |
|---|---|
| Ponto de entrada | Centrado no problema (Peffers, entrada 1) |
| Artefatos | (A1) o método TxGCL; (A2) o pipeline de avaliação `elab`, com protocolo temporal estrito e uma única leitura do teste |
| Ambiente | Detecção de transações ilícitas em Bitcoin, no dataset Elliptic++, com poucos rótulos |
| Avaliação | Experimento controlado: 290 células, 5 seeds pareadas, testes t com correção de Holm |
| Resultado | Negativo para A1: o TxGCL não supera os baselines fortes. A2 funcionou como projetado. |
| Iteração | Volta às atividades 1–2 e abre um novo ciclo, o próximo estudo |

```mermaid
flowchart LR
  P[1. Problema] --> O[2. Objetivos]
  O --> D[3. Projeto e desenvolvimento]
  D --> M[4. Demonstração]
  M --> E[5. Avaliação]
  E --> C[6. Comunicação]
  E -. resultado negativo .-> P
```

## Atividade 1: identificação do problema e motivação

- **Problema prático.** Em Bitcoin, rotular transações como ilícitas é caro e
  demorado. Um detector precisa funcionar com **poucos rótulos**: 1% a 5% dos
  nós rotulados do período de treino.
- **Problema de pesquisa.** Ainda não estava claro se o pré-treino
  auto-supervisionado (contrastivo) no grafo de transações extrai sinal **além
  dos atributos da própria transação**. A dúvida vale principalmente:
  - sob protocolo temporal estrito (treino nos passos 1–34, teste nos 35–49);
  - no choque do passo 43, quando um mercado ilícito sai do ar e todos os métodos
    da literatura degradam.
- **Motivação para um artefato de avaliação.** O estudo anterior
  (`hgcl-elliptic`, S002) tinha defeitos de implementação (A1–A11, SPEC D09) que
  tornaram sua matriz não avaliável. Por isso, o protocolo de avaliação também
  passou a ser tratado como artefato, com invariantes testadas automaticamente.

## Atividade 2: objetivos da solução

Os objetivos são as hipóteses da SPEC §1, avaliadas com F1 e MCC da classe ilícita
(SPEC §5):

| H | Objetivo da solução |
|---|---|
| H1 | Superar métodos supervisionados e tabulares com 1% e 5% de rótulos |
| H2 | Ganhar mais com o embedding quando os 72 atributos agregados são removidos (X110 vs X182) |
| H3 | Obter ganho maior ao mascarar um bloco funcional do que ao mascarar colunas sorteadas |
| H4 | Reduzir a degradação nos passos 43–49 com adaptação causal sem rótulos |
| H5 | Degradar menos que o uso só dos atributos quando atributos manipuláveis são perturbados |

**Critério de aceite (definido antes da execução).** "Superior" exige ao mesmo
tempo:
- IC95 > 0;
- p de Holm < 0,05;
- direção positiva em pelo menos 4 de 5 seeds;
- nenhuma piora na outra métrica primária.

Objetivos do artefato A2:
- nenhuma leitura de rótulos de teste antes da avaliação;
- uma única abertura do teste, com registro;
- reprodutibilidade por célula: pesos, scores, threshold e ambiente persistidos.

## Atividade 3: projeto e desenvolvimento

### A1: método TxGCL

- **Encoder.** GIN dirigido de 2 camadas × 128, treinado snapshot a snapshot no
  grafo Tx→Tx.
- **Duas visões.** Uma estocástica (perturbação de 0,1 em atributos e arestas) e
  uma de mascaramento de **bloco funcional** de atributos.
- **Positivos.** A própria transação, os vizinhos no grafo (nos dois sentidos) e
  10 vizinhos KNN por cosseno no snapshot (D04).
- **Perda.** InfoNCE multi-positivo simétrica, τ = 0,2, 100 épocas, Adam 1e-3.
- **Classificador.** MLP sobre H‖X com o encoder congelado.

### A2: pipeline de avaliação `elab`

| Componente | Arquivo |
|---|---|
| Preparação dos dados e digest | `src/elab/data/prepare.py` |
| Rótulos de teste selados | `src/elab/data/sealed.py` |
| Orçamentos de rótulos aninhados e estratificados | `src/elab/splits.py` |
| TxGCL (perda, KNN, visões) | `src/elab/methods/contrastive.py` |
| GCPAL e Inspection-L (baselines SSL) | `src/elab/methods/ssl.py` |
| Baselines tabulares e GNNs supervisionadas | `src/elab/methods/{tabular,supervised_gnn}.py` |
| Execução de células, shards e plano | `src/elab/runner/` |
| Robustez (H5) | `src/elab/robustness.py` |
| Avaliação, métricas e estatística | `src/elab/{evaluate,metrics,stats,report}.py` |

**Invariantes.** As 11 invariantes da SPEC §6 são verificadas por testes
(`tests/test_inv_*`). Exemplos:
- os rótulos de teste ficam selados e são abertos uma única vez;
- o z-score é ajustado só nos passos 1–34;
- a adaptação é causal;
- a matriz tem exatamente 290 células.

**Decisões.** Todas as decisões de projeto estão em SPEC §7 (D01–D14), com
justificativa. Antes da execução houve uma revisão de fidelidade às fontes
(D12–D13), que corrigiu os baselines.

## Atividade 4: demonstração

- **Smoke.** Os 16 tipos de célula rodaram em CPU e depois em GPU, com projeção
  de custo por família.
- **Execução completa.** A rodada `s003-run-003` executou **290/290 células** em
  3 máquinas (`lab-a/b/c`, GPUs RTX 3060 e 3080 Ti):
  - planejamento em shards: `results/s003/s003-run-003/plan.json` e `RUNBOOK.md`;
  - houve um *takeover* documentado: o shard 06 passou de uma máquina para outra
    (D14 i).
- **Ensaio.** Antes da abertura, `evaluate` e `report` rodaram sobre rótulos
  sorteados, sem ler o arquivo selado (D14 iv).

Para reproduzir:

```bash
elab prepare --data-root "$ELAB_DATA_ROOT"
elab plan --run-id <run-id>
elab run --run-id <run-id> --shard <nn>   # em cada máquina, conforme o RUNBOOK
elab evaluate --run-id <run-id>           # abertura única do teste
elab report --run-id <run-id>
python -m pytest -q
```

## Atividade 5: avaliação

A abertura única do teste foi em 2026-10-09 e está registrada em
`results/s003/s003-run-003/UNSEALED.json`. Os resultados completos estão em
`results/s003/s003-run-003/report.md` e `descriptive.md`.

### Comparações primárias (F1, ilícitas, passos 35–49)

| Comparação | 1% | 5% | Superior? |
|---|---|---|---|
| P1 TxGCL − GCPAL | −0,015 | +0,004 | não (empate) |
| P2 TxGCL − Random Forest | −0,304 | −0,319 | não (RF superior, p de Holm < 0,01) |
| P3 ΔH(X110) − ΔH(X182) | −0,026 | +0,039 | não |

### F1 médio em 5 seeds (X182)

| Método | 1% | 5% | 100% |
|---|---|---|---|
| TxGCL | 0,407 | 0,440 | 0,580 |
| GCPAL | 0,421 | 0,436 | 0,576 |
| MLP(X) | 0,361 | 0,450 | 0,548 |
| Random Forest | 0,711 | 0,759 | 0,800 |
| XGBoost | 0,560 | 0,742 | 0,789 |
| Inspection-L (DGI + RF) | 0,740 | 0,780 | 0,828 |

### Veredito por hipótese

| H | Resultado |
|---|---|
| H1 | **Não suportada.** O TxGCL supera as GNNs supervisionadas (GCN, GIN), mas perde para RF, XGBoost e Inspection-L. |
| H2 | **Não suportada.** A diferença de ΔH entre X110 e X182 não é significativa. |
| H3 | **Não suportada.** Mascarar um bloco funcional não supera o mascaramento sorteado. |
| H4 | **Não suportada.** A adaptação causal não reduz a queda após o passo 43. Todos os métodos colapsam ali (F1 43–49 < 0,1). |
| H5 | **Não suportada.** Não há diferença significativa de robustez em relação ao MLP(X). |

### Evidências de que A2 funcionou

- **Reprodução de valores publicados.** O Inspection-L obteve F1 0,828 com 100%
  dos rótulos, igual ao valor publicado. O MLP e a GCN ficaram em linha com os
  números de protocolo indutivo estrito da literatura.
- **Rastreabilidade.** Cada célula persiste scores, threshold, pesos, métricas de
  validação e ambiente (GPU, torch, CUDA).
- **Invariantes.** As invariantes passaram, e o teste foi aberto uma única vez.

### Interpretação

- **A1 não atingiu os objetivos.** O embedding contrastivo carrega sinal: H
  sozinho supera MLP(X), com p de Holm ≈ 0,02. Mesmo assim, ele não compete com
  modelos de árvore sobre os mesmos atributos.
- **A2 cumpriu seu papel.** Produziu um resultado negativo confiável, sem
  vazamento do teste, e reproduziu valores publicados.

## Atividade 6: comunicação

- **Neste repositório:**
  - `experiments/s003/SPEC.md` (desenho e decisões);
  - `results/s003/s003-run-003/` (relatório, tabelas descritivas e registro da
    abertura);
  - este documento.
- **Para a orientação:** relatório do S003 aos orientadores.
- **Artigo em preparação:** reporta o resultado negativo e o protocolo.

## Iteração: o próximo ciclo

Pela DSR, uma avaliação que não atinge os objetivos devolve o processo às
atividades 1–2. Foi o que aconteceu: o próximo estudo redefine o problema e os
objetivos.

O teste dos passos 35–49 **já foi visto**. Por isso, o próximo ciclo não pode
escolher um método com base nesses resultados e avaliá-lo de novo no mesmo teste
como se o teste estivesse intocado.

## Aderência às diretrizes de Hevner et al. (2004)

| Diretriz | Como o S003 atende |
|---|---|
| 1. Artefato | TxGCL (método) e `elab` (pipeline e protocolo de avaliação) |
| 2. Relevância do problema | Detecção de ilícitos com poucos rótulos (Atividade 1) |
| 3. Avaliação | Experimento controlado com 9 métodos, 4 frações de rótulos, 5 seeds e testes pareados com Holm |
| 4. Contribuições | Evidência negativa controlada sobre o pré-treino contrastivo; protocolo reprodutível com abertura única do teste |
| 5. Rigor | Critério de aceite definido antes; invariantes testadas; decisões registradas (SPEC §7) |
| 6. Design como busca | Ciclos anteriores (S000–S002) e a volta às atividades 1–2 após o S003 |
| 7. Comunicação | SPEC, relatórios, este documento e o artigo |

## Declaração de uso de IA

- **Ferramenta:** Claude Code (Anthropic), modelo Claude Opus 5.5 (`claude-opus-5-5`).
- **O que foi gerado:** o texto deste documento. A IA leu e organizou o conteúdo
  de `experiments/s003/SPEC.md` e `results/s003/s003-run-003/report.md` e
  `descriptive.md`.
- **Como foi verificado:**
  - todos os números foram copiados desses arquivos, sem cálculo novo;
  - o mapeamento DSR foi revisado pelo pesquisador antes da entrega;
  - o teste `tests/test_no_private_info.py` confirmou que não há IPs nem nomes de
    máquinas.
- **Código do estudo:** o desenho do S003 é do pesquisador. O código em `src/elab/`
  também foi desenvolvido com o Claude Code, com o pesquisador definindo e
  revisando a SPEC. As invariantes da SPEC §6 são verificadas por testes
  automatizados.
