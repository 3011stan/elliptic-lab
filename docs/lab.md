# Execução no laboratório (manual, via GitHub)

As máquinas **não compartilham disco**. Cada uma clona o mesmo repositório privado, prepara os
dados localmente e roda **shards**: grupos de células que compartilham o mesmo pré-treino.

A execução é **manual e sem reserva dinâmica**: o `plan.json` já diz qual máquina roda qual
shard, e em que ordem. O `RUNBOOK.md` gerado junto com o plano lista, para cada máquina, o
comando de cada shard seguido dos comandos de publicação. Você roda um shard, publica, e passa
para o próximo.

**Regra de ouro:** nada de IP, hostname ou credencial no repositório. A máquina é identificada só
por `ELAB_MACHINE` (`lab-a`, `lab-b`, `lab-c`) e pela especificação detectada (GPU, CPU, RAM).

## Por que não há conflito no git

- Cada shard pertence a uma única máquina, e cada célula pertence a um único shard. Uma máquina
  só **cria arquivos novos** em `cells/<célula>/` dos seus shards e em `shards/shard-XX.json`.
- Nenhum arquivo é editado por duas máquinas. O `plan.json` e o `RUNBOOK.md` são escritos uma
  única vez, no Mac, antes de tudo.
- Por isso, `git pull --rebase && git push` só intercala commits e nunca pede resolução manual.
  Se o push for recusado porque outra máquina publicou antes, basta repetir essa linha.
- O `elab run` recusa um shard que não seja desta máquina (`ELAB_MACHINE`), salvo com `--takeover`.

## Ordem geral

| # | Onde | O quê | Comando |
|---|---|---|---|
| 1 | Mac | Commit inicial + push | feito |
| 2 | lab-a | Primeira vez na máquina | ver "Primeira vez em cada máquina" |
| 3 | lab-a | Smoke em GPU + publicar a medição | ver "Smoke" |
| 4 | Mac | Ajustar `execution.cost_hints` pela medição (e cortes, se necessários) + commit + push | edição em `experiments/s003/config.yaml` |
| 5 | Mac | Gerar o plano e o roteiro + commit + push | ver "Plano" |
| 6 | lab-b, lab-c | Primeira vez na máquina (já com o código do passo 5) | idem ao passo 2 |
| 7 | lab-a, lab-b, lab-c **em paralelo** | Seguir a seção da própria máquina no `RUNBOOK.md`, um shard por vez | ver "Rodando" |
| 8 | Qualquer lugar | Acompanhar | `git pull && elab status --run-id s003-run-001` |
| 9 | Mac | Avaliação única + relatório + commit + push | ver "Avaliação" |

Depois do passo 5, **ninguém altera `src/`, `experiments/` ou `requirements/`** até o fim da
execução: o `elab run` recusa código diferente do commit gravado no `plan.json`.

## Primeira vez em cada máquina

Sessão persistente (um shard leva horas e não pode morrer com o SSH). Se a máquina não tiver
`tmux`, use o do Nix:

```bash
nix shell nixpkgs#tmux -c tmux new -s elab    # depois de cair: nix shell nixpkgs#tmux -c tmux attach -t elab
```

Git com o token (uma vez por máquina; nunca ponha o token na URL):

```bash
unset SSH_ASKPASS GIT_ASKPASS                 # no NixOS/KDE, evita a janela gráfica de senha via SSH
git config --global --unset-all credential.helper
git config --global --add credential.helper ''      # descarta helpers do sistema
git config --global --add credential.helper store   # grava em ~/.git-credentials
git config --global user.name  "Stanrley Barbosa"
git config --global user.email "3011stan@gmail.com"
read -rs GH_TOKEN                             # cole o token e tecle Enter (não aparece na tela)
echo ${#GH_TOKEN}                             # só o tamanho: ~93 (github_pat_) ou 40 (ghp_); 0 = não colou
printf 'protocol=https\nhost=github.com\nusername=3011stan\npassword=%s\n\n' "$GH_TOKEN" | git credential approve
unset GH_TOKEN
chmod 600 ~/.git-credentials
git ls-remote https://github.com/3011stan/elliptic-lab.git   # deve listar refs sem pedir senha
```

Repositório, ambiente e dados:

```bash
git clone https://github.com/3011stan/elliptic-lab.git && cd elliptic-lab   # usa o token do cache
bash scripts/install-hooks.sh                 # hook que barra IPs (é por clone)
nix develop                                   # ambiente FHS com python3.11 + uv
bash scripts/lab/environment.sh               # cria .venv-lab a partir do lock CUDA
source .venv-lab/bin/activate
python -m pytest -q                           # ~10 s: valida o ambiente
bash scripts/lab/download-data.sh             # baixa os 3 CSVs do Drive para data/ e confere o SHA-256
export ELAB_MACHINE=lab-a                     # rótulo DESTA máquina: lab-a, lab-b ou lab-c
export ELAB_DATA_ROOT=$PWD/data/elliptic-plus-plus/raw
elab prepare                                  # imprime o data_digest (deve começar com cd346fb48490f6d0)
export ELAB_PREPARED=artifacts/prepared/cd346fb48490f6d0
```

Em toda sessão nova de terminal: `nix develop`, `source .venv-lab/bin/activate` e os três
`export` acima.

## Smoke (só lab-a, antes do plano)

```bash
elab smoke                                    # ~minutos; grava results/s003/smoke/lab-a.json
git add results/s003/smoke
git commit -m "smoke(s003): lab-a"
git pull --rebase && git push
```

## Plano (Mac)

```bash
git pull
elab plan --run-id s003-run-001               # grava plan.json + RUNBOOK.md
git add results/s003/s003-run-001
git commit -m "plan(s003): s003-run-001"
git push
```

## Rodando (cada máquina, em paralelo)

Abra `results/s003/s003-run-001/RUNBOOK.md` (ou rode `elab runbook --run-id s003-run-001`) e
siga **só a seção da sua máquina**, na ordem. Cada passo tem esta forma:

```bash
elab run --run-id s003-run-001 --shard 04
git add results/s003/s003-run-001
git commit -m "run(s003): s003-run-001 shard 04 (lab-a)"
git pull --rebase && git push
```

Rode um shard por vez em cada máquina. Os shards de prioridade 1 aparecem primeiro em todas as
máquinas: se o prazo apertar, é o que estará pronto.

## Se algo der errado

- **O shard parou no meio (queda, SSH, energia), na mesma máquina:** rode o mesmo `elab run`
  de novo. As células já concluídas são puladas, e o pré-treino vem do cache local. Depois,
  publique normalmente.
- **Uma máquina morreu de vez:** em outra máquina, para cada shard pendente dela, rode
  `elab run --run-id s003-run-001 --shard XX --takeover` e publique. Antes, faça `git pull`:
  as células que a máquina morta já publicou são puladas. O `shards/shard-XX.json` registra
  quem rodou de fato.
- **Push recusado:** `git pull --rebase && git push` de novo. Se o rebase parar com conflito,
  pare e me consulte: isso não deveria acontecer e indica que alguém editou um arquivo comum.
- **Erro dentro de uma célula:** pare e me consulte. Não corrija o código no meio da execução.
  Uma correção exige um plano novo (`s003-run-002`).

## O que vai para o git

- `results/s003/<run>/plan.json`, `RUNBOOK.md`: escritos uma vez, no Mac.
- `results/s003/<run>/shards/shard-XX.json`: conclusão do shard (máquina, commit, tempo).
- `results/s003/<run>/cells/<célula>/cell.json` + `scores.npz` (float16): resultados por célula.
- Nunca: dados, cache de pré-treino, pesos de modelos, logs com caminhos locais.

## Acompanhar

```bash
git pull && elab status --run-id s003-run-001  # shard, máquina, células prontas, estado
```

## Avaliação (uma única vez, no Mac)

```bash
git pull
elab evaluate --run-id s003-run-001 && elab report --run-id s003-run-001
git add results/s003/s003-run-001
git commit -m "evaluate(s003): s003-run-001"
git push
```

O `evaluate` exige as 290 células e grava `UNSEALED.json`; uma segunda tentativa é recusada.
