# S003 · TxGCL: pré-treino contrastivo em Tx→Tx sob escassez de rótulos

Versão 2 (redesenho), 2026-10-07. **Status: desenho aprovado em 2026-10-07.**

## 1. Pergunta e hipóteses

**Pergunta.** Este estudo quer saber quatro coisas, sempre sob escassez de rótulos
e com protocolo temporal estrito no Elliptic++:

1. O pré-treino auto-supervisionado (contrastivo) no grafo Tx→Tx extrai sinal
   além dos atributos da transação?
2. De quais blocos de atributos esse ganho depende?
3. Ele degrada menos no choque do passo 43, inclusive com adaptação
   auto-supervisionada causal?
4. Quão robusto ele é à perturbação de atributos manipuláveis?

**Notação.**
- **X** são os atributos da transação.
- **H** é o embedding aprendido sem rótulos.
- **Ganho de H sobre X** é `ΔH = métrica(H‖X) − métrica(X-only)`, medido com o
  mesmo classificador, os mesmos rótulos e a mesma seed.

| H | Enunciado | Família |
|---|---|---|
| H1 | O pré-treino auto-supervisionado supera os métodos supervisionados e os tabulares em 1% e 5% | `main` |
| H2 | O ΔH aumenta quando os 72 atributos agregados são removidos de X (X110 vs X182) | `main` + `features` |
| H3 | Mascarar um bloco funcional supera mascarar colunas sorteadas (individuais ou em grupos de mesmo tamanho) | `ablation` |
| H4 | A adaptação auto-supervisionada causal reduz a degradação nos passos 43–49 | `adaptation` |
| H5 | H‖X degrada menos que X-only quando os atributos manipuláveis são perturbados | só avaliação |

Ablações de componentes, que não são hipóteses próprias:
- `no_knn` (componente herdado do GCPAL);
- `no_edge_dropout`;
- `reverse_edges` (agregação nos dois sentidos).

## 2. Dados e protocolo

- **Fonte.** Elliptic++, grafo Tx→Tx dirigido (A→B quando B gasta uma saída de A).
  São 49 snapshots independentes, com 0 arestas entre passos.
- **Conjuntos de atributos.**
  - **X182** = 93 locais + 72 agregados de 1 salto + 17 aumentados.
  - **X110** = 93 locais + 17 aumentados.
  - `time step` e `txId` nunca entram como atributo.
- **Treino e validação: passos 1–34.**
  - Pré-treino com **todos** os nós, sem rótulos.
  - Orçamento de rótulos por seed: pools fixos de 80% (ajuste) e 20% (validação),
    estratificados por classe. A fração é um prefixo de cada pool, então os
    orçamentos são aninhados. **O orçamento declarado inclui a validação.**
  - O z-score é ajustado só nos passos 1–34.
- **Teste: passos 35–49, inferência snapshot a snapshot.**
  - Os rótulos ficam selados e são liberados **uma única vez**, depois que toda a
    matriz tiver pesos, thresholds e scores persistidos.
  - **Exceção declarada (H4):** a família `adaptation` usa os **atributos sem
    rótulo** dos passos ≤ t para continuar o pré-treino antes de prever t. Nunca
    usa rótulos de teste.
- **Seeds:** 11, 23, 37, 53, 71.

## 3. Métodos

Todos usam encoder GIN dirigido de 2 camadas × 128 (ou a GNN correspondente) e
treinam snapshot por snapshot.

| Método | Pré-treino | Classificador | Pergunta que responde |
|---|---|---|---|
| `mlp_x` | — | MLP(X) | Referência de ΔH |
| `random_forest` | — | RF(X), 300 árvores | Tabular forte (Maganti 2026: F1 0,82 em AF) |
| `xgboost` | — | XGB(X), 500 árvores | Tabular forte |
| `gcn`, `graphsage`, `gin` | — | supervisionado de ponta a ponta | O grafo sem pré-treino ajuda? |
| `inspection_l_dgi` | DGI, GIN com BatchNorm no MLP interno | RF(H‖X), 100 árvores | SSL clássico (Lo 2022) |
| `gcpal` | GCL com 3 visões (2 estocásticas + visão KNN top-k(XXᵀ), k = 15), λ = 0,1, negativos em mini-batches de 128 | MLP(H‖X) | SSL de referência (Lu & Wang 2024) |
| **`s003_txgcl`** | GCL com 2 visões (estocástica + bloco funcional) | MLP(H‖X), encoder congelado | Método proposto |

Detalhes do pré-treino do TxGCL:
- **Positivos:** a própria transação + vizinhos no grafo (A, nos dois sentidos) +
  10 KNN cosseno no snapshot (D04).
- **Negativos:** os demais nós do snapshot.
- **Perda:** InfoNCE multi-positivo simétrica, τ = 0,2.
- **Treino:** 100 épocas, Adam 1e-3.
- **Perturbação da visão estocástica:** atributos 0,1 e arestas 0,1.

## 4. Matriz

A fonte da verdade é `matrix.yaml`. São **290 células**:

| Família | Composição | Células |
|---|---|---|
| `main` | 9 métodos × {1, 5, 10, 100}% × 5 seeds, X182 | 180 |
| `features` | {mlp_x, rf, xgb, dgi, gcpal, txgcl} × {1, 5}% × 5 seeds, X110 | 60 |
| `representation` | txgcl `h_only` × 1% × 5 | 5 |
| `ablation` | txgcl {no_knn, no_edge_dropout, random_individual, random_groups} × 1% × 5 | 20 |
| `reverse_edges` | txgcl com arestas reversas × 1% × 5 | 5 |
| `adaptation` | {txgcl, gcpal} × {1, 5}% × 5, X182 | 20 |

**Cache de pré-treino.** A chave é a especificação do pré-treino (método,
conjunto de atributos, variante e seed). A fração não entra na chave. São cerca
de 70 pré-treinos completos, além das continuações da `adaptation`.

## 5. Critério de sucesso

**Métricas:**
- **Primárias:** F1 e MCC da classe ilícita, pooled nos passos 35–49.
- **Secundárias:**
  - Precision, Recall e PR-AUC da classe ilícita;
  - as mesmas métricas **separadas em 35–42 e 43–49**;
  - métricas por snapshot;
  - **yield@k**: fração de ilícitas no top-k% de score em cada snapshot, com
    k ∈ {1%, 5%};
  - diagnósticos do embedding: alignment, uniformity e effective rank.

**Comparações primárias.** São 6, cada uma em 1% e em 5%, com teste t pareado
nas 5 seeds e Holm aplicado separadamente para F1 e para MCC:

| Código | Comparação |
|---|---|
| P1 | txgcl − gcpal (X182) |
| P2 | txgcl − random_forest (X182) |
| P3 | ΔH_txgcl(X110) − ΔH_txgcl(X182) |

**Regra para afirmar "superior":** IC95 > 0, p de Holm < 0,05, direção positiva
em pelo menos 4 de 5 seeds e nenhuma piora na outra métrica primária.

**Secundárias.** Usam o mesmo teste, com Holm dentro de cada família e métrica, e são
reportadas como evidência de apoio:
- **H1:** txgcl − cada baseline restante (mlp_x, xgboost, gcn, graphsage, gin,
  inspection_l_dgi), em 1% e 5%. RF e GCPAL já estão nas primárias.
- **H3:** txgcl − `random_individual` e − `random_groups`. As ablações de componente
  (`no_knn`, `no_edge_dropout`) formam uma família própria.
- **H4:** adaptado − estático, em F1 total, 35–42 e 43–49.
- **H5:** Δ(txgcl) − Δ(mlp_x) da queda de recall e de F1 sob cada perturbação, por
  fração e conjunto de atributos. Positivo = H‖X degrada menos que X-only.

**Threshold:** fixo em 0,5 para todos os métodos (D12).

## 6. Invariantes

| # | Invariante | Teste que a garante |
|---|---|---|
| 1 | Nenhuma leitura de rótulos 35–49 antes do `evaluate`; um único unseal registrado | `test_inv_01_sealed` |
| 2 | z-score e KNN ajustados só em 1–34 ou dentro do snapshot | `test_inv_02_fit_only` |
| 3 | Épocas efetivas iguais às do config; nenhum hiperparâmetro em assinatura de função | `test_inv_03_config_only` |
| 4 | Toda GNN recebe o `edge_index` do próprio snapshot | `test_inv_04_edges` |
| 5 | Orçamentos aninhados e estratificados, com a validação dentro do orçamento | `test_inv_05_budgets` |
| 6 | Mesmos dados preparados (digest) e mesmos orçamentos que o hgcl-elliptic | `test_inv_06_port_equivalence` |
| 7 | Perda e KNN vetorizados numericamente equivalentes às versões de referência | `test_inv_07_loss_knn` |
| 8 | A `adaptation` só usa atributos de passos ≤ t para prever t | `test_inv_08_causal_adaptation` |
| 9 | Toda célula persiste scores de teste, threshold, pesos e métricas de validação | `test_inv_09_artifacts` |
| 10 | `random_groups` tem partição fixa por seed | `test_inv_10_random_groups` |
| 11 | A expansão do `matrix.yaml` resulta em exatamente 290 células únicas | `test_inv_11_matrix` |

## 7. Decisões

Registro só de acréscimo. Formato: `Dxx · data · decisão · porquê`.

- D01 · 2026-09-26 · Alvo = transação; grafo Tx→Tx · Comparabilidade com a literatura e nenhum vazamento de atributos de endereço.
- D02 · 2026-10-06 · 182 atributos; TxGCL com 2 visões, KNN só como positivo · Alinhado ao código e a D003-005/009 do hgcl-elliptic.
- D03 · 2026-10-07 · Redesenho: H2 (blocos), H4 (adaptação), H5 (robustez), yield@k, recorte 35–42/43–49 · Lacunas: Maganti 2026, Malik 2026, Lo 2022 §5.3, Frankart 2026.
- D04 · 2026-10-07 · Positivos idênticos no TxGCL e no GCPAL: a própria transação + vizinhos Tx→Tx nos dois sentidos + 10 KNN cosseno no snapshot. O encoder continua dirigido (`source_to_target`) · O GCPAL é omisso sobre a simetria de A. Usar o mesmo M_P nos dois métodos isola o efeito da segunda visão. Não há vazamento, porque predecessores e sucessores estão no mesmo snapshot. A agregação nos dois sentidos é testada em `reverse_edges`.
- D05 · 2026-10-07 · GCPAL fiel às fórmulas do artigo: 3 visões, `L = λ·L(G′,G″) + (1−λ)·L(G″,G_KNN)`, K = 10, GIN 2×128, Adam 1e-3. Os valores que o artigo não informa ficam iguais aos do TxGCL: perturbação de arestas e de atributos 0,1, τ = 0,2, λ = 0,5, 100 épocas · Fonte omissa; a omissão é declarada na metodologia.
- D06 · 2026-10-07 · Inspection-L fiel a Lo et al. 2022: DGI com corrupção por permutação de linhas de X, GIN 2×128, encoder **compartilhado e treinado em sequência** nos snapshots 1–34, 300 épocas por snapshot, Adam 1e-4, RF de 100 árvores sobre H‖X · Corrige o A6 (antes era RF(H ‖ zeros)).
- D07 · 2026-10-07 · O benchmark principal é **estático**: todo encoder fica congelado no passo 34. A adaptação causal é uma família separada, aplicada igualmente a TxGCL e GCPAL. Para cada t ∈ 35..49: (1) continuar o SSL por 10 épocas sobre os snapshots 1..t, partindo do encoder de t−1; (2) refazer a busca e o refit do MLP com o mesmo orçamento de 1–34; (3) prever t · Evita comparar um método adaptado contra baselines estáticos, sem nenhum uso de rótulos de teste.
- D08 · 2026-10-07 · Robustez (H5), só avaliação, sobre as células de 1% e 5%. Duas perturbações dos nós de teste:
  - **(a) Principal, no espaço do problema:** k ∈ {1, 2, 3} saídas "dust" na própria transação. Atualização determinística dos 17 aumentados (contagem de saídas, somas, mín/média/mediana, `size`, `fees`), com re-normalização pelo scaler de 1–34. Nenhuma aresta nova (dust não gasto não cria Tx→Tx).
  - **(b) Secundária, sensibilidade:** ruído gaussiano σ ∈ {0,1; 0,5; 1,0} no bloco de agregados.

  A medida é a queda de recall e de F1 com o threshold congelado. **Limitação declarada:** os 93 locais e os 72 agregados são anonimizados e não podem ser recalculados.
- D09 · 2026-10-07 · Hotfix no hgcl-elliptic descartado; matriz `s003-matrix-002` sem valor de resultado · Os defeitos A1 a A11 tornam a matriz não avaliável.
- D10 · 2026-10-07 · Detalhes de protocolo fixados na implementação:
  - **(i)** O digest dos dados = hashes dos 3 CSVs + versão da preparação. É portável entre ARM e x86, e cada máquina verifica o dela contra `config.yaml`.
  - **(ii)** Na robustez (a), `out_BTC_median` e `out_BTC_max` ficam inalterados, porque os valores individuais das saídas não estão no dataset.
  - **(iii)** O cenário de ataque é "só as ilícitas perturbadas": na avaliação, usa-se o score perturbado nas ilícitas e o limpo nas demais. É uma aproximação, porque ignora o efeito da perturbação nos vizinhos via mensagem.
  - **(iv)** O yield@k é calculado sobre os nós rotulados de cada snapshot.
  - **(v)** As GNNs supervisionadas e os embeddings são calculados sobre a união disjunta dos snapshots, o que é equivalente a processá-los separadamente.

  · Registro do que o código faz; nenhum desses pontos muda as hipóteses.
- D11 · 2026-10-08 · Não-determinismo de GPU aceito, sem modo determinístico · A agregação por soma em CUDA (PyG) usa operações atômicas, então execuções repetidas diferem na ordem de ponto flutuante, mesmo na mesma máquina. A variação é tratada estatisticamente, como em GCPAL e HeteroGCL (5 seeds, média ± desvio; o HeteroGCL também usa t pareado): 5 seeds pareadas, Holm, IC95, d_z e regra de ≥ 4/5 seeds. A comparação adaptado − estático parte do mesmo encoder salvo, na mesma máquina (grupo e shard compartilhados). Cada célula registra GPU, torch e CUDA. No artigo, isso aparece como uma frase na seção de reprodutibilidade.
- D12 · 2026-10-08 · Revisão de fidelidade antes da execução (pente fino contra o NotebookLM). Nenhuma célula tinha rodado; o plano `s003-run-001` fica obsoleto:
  - **(i) Downstream MLP.** O early stopping passa a usar a perda BCE de validação, até 1000 épocas com paciência 50 (a paciência do GCPAL, §5.1.4). O refit usa o número de épocas da melhor época. Antes, o early stopping usava o F1 de validação, que é quantizado (7 ilícitas na validação em 1%), e o refit rodava 100 épocas fixas. Em 100%, o MLP estava subtreinado: F1 de validação de 0,83 em 100 épocas contra 0,935 em 2000.
  - **(ii) Visão KNN do GCPAL.** Cada nó passa a agregar dos seus k vizinhos (A_KNN·X, Eq. 4). Antes, a visão estava transposta.
  - **(iii) Valores do GCPAL do artigo para o Elliptic:** λ = 0,1 (§5.4.1, Fig. 2a), k = 15 (Fig. 2c), mini-batch de 128 para os negativos (Fig. 3a) e α = β = 0,1 (Fig. 3b, já em uso). A visão KNN usa produto escalar `top-k(XXᵀ)` sobre o X de entrada (z-score). O τ não é informado para o Elliptic e fica em 0,2. **Substitui, só para o GCPAL, o K = 10 por cosseno do D04 e o λ = 0,5 do D05.** O TxGCL continua com 10 KNN por cosseno. Implementação: o encoder roda no snapshot inteiro e a perda é a média dos mini-batches, com um passo do otimizador por snapshot (o mesmo custo de antes).
  - **(iv) Inspection-L:** GIN de 2 camadas com MLP interno `Linear → BatchNorm → ReLU → Linear → ReLU` (§4.1, Fig. 2), no lugar da LayerNorm externa.
  - **(v) Threshold fixo em 0,5** para todos os métodos, como nas fontes, que não ajustam o threshold. Na validação de 1%, com 7 ilícitas, a escolha era só ruído.
  - **(vi) Adaptação:** as sementes das visões continuam a contagem de épocas entre os passos t, em vez de repetir as mesmas perturbações.
  - **(vii) Relatório:** H1 contra todos os baselines; H5 com teste pareado e Holm; H3 separada das ablações de componente (§5).

  · Correções de modelagem e de fidelidade às fontes. As hipóteses e a matriz (290 células) não mudam.
- D13 · 2026-10-08 · MLP downstream com **500 épocas fixas, sem early stopping**, no ajuste e no refit. A validação só escolhe hidden × lr × wd, pelo (F1, MCC) de validação e, no empate, pela menor perda de validação. **Substitui o D12(i).** Vale igualmente para `mlp_x`, `gcpal` e `s003_txgcl`; a perda ponderada (`pos_weight`) também é a mesma nos três, para que P1 compare só o pré-treino · Medido nos dados reais (mlp_x, seeds 11 e 23, F1 de validação no threshold 0,5): a parada pela perda de validação, ponderada, parava cedo demais (época 32–44 em 1–10%). A perda volta a subir enquanto a classificação ainda melhora: em 5%, F1 de 0,673–0,681 com a parada pela perda contra 0,862–0,866 com 500 épocas fixas. Parar pelo F1 de validação não serve, porque a validação de 1% tem 7 ilícitas. Precedente: o Elliptic++ (Elmougy & Liu, §4.2) usa 500 épocas fixas; nenhuma fonte do notebook usa 1000 nem para pela perda. Em 100%, 1000 épocas dariam cerca de +0,02 a +0,03 de F1 de validação; fica declarado como limitação da ponta da curva da H1. O GCPAL original usa BCE sem ponderação; essa diferença é declarada.

- D14 · 2026-10-09 · Registro da execução `s003-run-003` e correções de texto, sem mudança de código nem de desenho:
  - **(i) Takeover.** O lab-b desligou durante o shard 06, sem nenhuma célula publicada. O shard foi rodado inteiro no lab-c com `--takeover`; o `shards/shard-06.json` registra `assigned_to: lab-b` e a máquina real.
  - **(ii) GPUs (complementa o D11).** As 290 células rodaram em GPUs da série 30: RTX 3060 (lab-a e lab-c, 268 células) e RTX 3080 Ti (lab-b, 22 células do shard 02). Cada célula registra GPU, torch e CUDA.
  - **(iii) Correção do texto do D10(iii).** Os scores perturbados são calculados com **todos** os nós de teste perturbados; a composição usa o score perturbado só nas ilícitas. Para os métodos com grafo, o score da ilícita já inclui o efeito dos vizinhos perturbados via mensagem, um cenário mais duro para eles do que para o `mlp_x`. A opção de também reportar o cenário "todos perturbados" (como no GCPAL, §5.4.6) foi descartada antes da abertura.
  - **(iv) Ensaio e abertura.** Antes do unseal, `evaluate` e `report` rodaram sobre uma cópia da execução com rótulos sorteados, sem ler o arquivo selado. A abertura única foi em 2026-10-09.
  - **(v) Limitação conhecida do `cells.csv`.** As colunas `diag_*` não aparecem, porque o polars infere o esquema nas primeiras 100 linhas e a primeira célula com diagnósticos é a 121ª. Os diagnósticos não dependem de rótulos e estão em cada `cell.json`; serão tabelados a partir dali, junto com precision, recall e yield@5% (descritivos).

  · Documentação do que aconteceu na execução.

## 8. Estado

- [x] R0 esqueleto, ambiente, hook anti-IP, AGENTS.md (2026-10-07)
- [x] R1 dados e orçamentos: snapshots e orçamentos idênticos ao hgcl-elliptic (`test_inv_06`)
- [x] R2 runner, cache, shards atribuídos por máquina no plano, artefatos
- [x] R3 tabulares e GNNs supervisionadas
- [x] R4 DGI, GCPAL, TxGCL, adaptação, robustez; evaluate e report (teste e2e sintético com 290 células)
- [x] Smoke local em CPU, com os 16 tipos de célula sem erro
- [x] Smoke em GPU no lab-a (2026-10-08), com projeção de duração por família
- [x] Revisão de fidelidade (D12)
- [x] Smoke no lab-a pós-D12; plano `s003-run-002`, obsoleto pelo D13 antes de rodar
- [x] D13: MLP com 500 épocas fixas
- [x] Smoke no lab-a pós-D13 (recalibrar os custos)
- [x] Plan `s003-run-003` (290 células) e aprovação
- [x] Run `s003-run-003`: 290/290 células (2026-10-09)
- [x] Evaluate (unseal único, 2026-10-09) e robustez
- [x] Report (`results/s003/s003-run-003/report.md`)
