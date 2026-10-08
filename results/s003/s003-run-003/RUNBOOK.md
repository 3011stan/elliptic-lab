# Roteiro da execução s003-run-003

Código fixado no commit `f603e602abc392b7bc9958d729b9daa663fbb6ac`. As máquinas rodam em paralelo; dentro de cada máquina, um shard por vez, na ordem.

Em cada máquina, antes do primeiro shard: `git pull` e `export ELAB_MACHINE=<rótulo>`.

## lab-a (2 shards, custo 8298)

### lab-a · passo 1: shard 01 (prioridade 1, 47 células, custo 4141)

```bash
elab run --run-id s003-run-003 --shard 01
git add results/s003/s003-run-003
git commit -m "run(s003): s003-run-003 shard 01 (lab-a)"
git pull --rebase && git push
```

### lab-a · passo 2: shard 05 (prioridade 1, 31 células, custo 4156)

```bash
elab run --run-id s003-run-003 --shard 05
git add results/s003/s003-run-003
git commit -m "run(s003): s003-run-003 shard 05 (lab-a)"
git pull --rebase && git push
```

## lab-b (2 shards, custo 8307)

### lab-b · passo 1: shard 02 (prioridade 1, 22 células, custo 4158)

```bash
elab run --run-id s003-run-003 --shard 02
git add results/s003/s003-run-003
git commit -m "run(s003): s003-run-003 shard 02 (lab-b)"
git pull --rebase && git push
```

### lab-b · passo 2: shard 06 (prioridade 1, 142 células, custo 4149)

```bash
elab run --run-id s003-run-003 --shard 06
git add results/s003/s003-run-003
git commit -m "run(s003): s003-run-003 shard 06 (lab-b)"
git pull --rebase && git push
```

## lab-c (3 shards, custo 8813)

### lab-c · passo 1: shard 03 (prioridade 1, 16 células, custo 4125)

```bash
elab run --run-id s003-run-003 --shard 03
git add results/s003/s003-run-003
git commit -m "run(s003): s003-run-003 shard 03 (lab-c)"
git pull --rebase && git push
```

### lab-c · passo 2: shard 04 (prioridade 1, 27 células, custo 4126)

```bash
elab run --run-id s003-run-003 --shard 04
git add results/s003/s003-run-003
git commit -m "run(s003): s003-run-003 shard 04 (lab-c)"
git pull --rebase && git push
```

### lab-c · passo 3: shard 07 (prioridade 2, 5 células, custo 562)

```bash
elab run --run-id s003-run-003 --shard 07
git add results/s003/s003-run-003
git commit -m "run(s003): s003-run-003 shard 07 (lab-c)"
git pull --rebase && git push
```
