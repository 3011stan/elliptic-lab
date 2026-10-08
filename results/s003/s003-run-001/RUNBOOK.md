# Roteiro da execução s003-run-001

Código fixado no commit `5593868e2cfe28027ac7183bcd957d18d0c99530`. As máquinas rodam em paralelo; dentro de cada máquina, um shard por vez, na ordem.

Em cada máquina, antes do primeiro shard: `git pull` e `export ELAB_MACHINE=<rótulo>`.

## lab-a (2 shards, custo 6700)

### lab-a · passo 1: shard 01 (prioridade 1, 24 células, custo 3364)

```bash
elab run --run-id s003-run-001 --shard 01
git add results/s003/s003-run-001
git commit -m "run(s003): s003-run-001 shard 01 (lab-a)"
git pull --rebase && git push
```

### lab-a · passo 2: shard 04 (prioridade 1, 70 células, custo 3337)

```bash
elab run --run-id s003-run-001 --shard 04
git add results/s003/s003-run-001
git commit -m "run(s003): s003-run-001 shard 04 (lab-a)"
git pull --rebase && git push
```

## lab-b (3 shards, custo 7243)

### lab-b · passo 1: shard 02 (prioridade 1, 24 células, custo 3364)

```bash
elab run --run-id s003-run-001 --shard 02
git add results/s003/s003-run-001
git commit -m "run(s003): s003-run-001 shard 02 (lab-b)"
git pull --rebase && git push
```

### lab-b · passo 2: shard 05 (prioridade 1, 54 células, custo 3335)

```bash
elab run --run-id s003-run-001 --shard 05
git add results/s003/s003-run-001
git commit -m "run(s003): s003-run-001 shard 05 (lab-b)"
git pull --rebase && git push
```

### lab-b · passo 3: shard 07 (prioridade 2, 5 células, custo 545)

```bash
elab run --run-id s003-run-001 --shard 07
git add results/s003/s003-run-001
git commit -m "run(s003): s003-run-001 shard 07 (lab-b)"
git pull --rebase && git push
```

## lab-c (2 shards, custo 6730)

### lab-c · passo 1: shard 03 (prioridade 1, 35 células, custo 3378)

```bash
elab run --run-id s003-run-001 --shard 03
git add results/s003/s003-run-001
git commit -m "run(s003): s003-run-001 shard 03 (lab-c)"
git pull --rebase && git push
```

### lab-c · passo 2: shard 06 (prioridade 1, 78 células, custo 3351)

```bash
elab run --run-id s003-run-001 --shard 06
git add results/s003/s003-run-001
git commit -m "run(s003): s003-run-001 shard 06 (lab-c)"
git pull --rebase && git push
```
