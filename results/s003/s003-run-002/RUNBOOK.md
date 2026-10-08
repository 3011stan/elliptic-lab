# Roteiro da execução s003-run-002

Código fixado no commit `92d03d62ce05806ddc02d9d7f847e2ca7f94b91b`. As máquinas rodam em paralelo; dentro de cada máquina, um shard por vez, na ordem.

Em cada máquina, antes do primeiro shard: `git pull` e `export ELAB_MACHINE=<rótulo>`.

## lab-a (2 shards, custo 10836)

### lab-a · passo 1: shard 01 (prioridade 1, 47 células, custo 5425)

```bash
elab run --run-id s003-run-002 --shard 01
git add results/s003/s003-run-002
git commit -m "run(s003): s003-run-002 shard 01 (lab-a)"
git pull --rebase && git push
```

### lab-a · passo 2: shard 06 (prioridade 1, 144 células, custo 5411)

```bash
elab run --run-id s003-run-002 --shard 06
git add results/s003/s003-run-002
git commit -m "run(s003): s003-run-002 shard 06 (lab-a)"
git pull --rebase && git push
```

## lab-b (2 shards, custo 10830)

### lab-b · passo 1: shard 02 (prioridade 1, 22 células, custo 5413)

```bash
elab run --run-id s003-run-002 --shard 02
git add results/s003/s003-run-002
git commit -m "run(s003): s003-run-002 shard 02 (lab-b)"
git pull --rebase && git push
```

### lab-b · passo 2: shard 04 (prioridade 1, 23 células, custo 5416)

```bash
elab run --run-id s003-run-002 --shard 04
git add results/s003/s003-run-002
git commit -m "run(s003): s003-run-002 shard 04 (lab-b)"
git pull --rebase && git push
```

## lab-c (3 shards, custo 11340)

### lab-c · passo 1: shard 03 (prioridade 1, 22 células, custo 5413)

```bash
elab run --run-id s003-run-002 --shard 03
git add results/s003/s003-run-002
git commit -m "run(s003): s003-run-002 shard 03 (lab-c)"
git pull --rebase && git push
```

### lab-c · passo 2: shard 05 (prioridade 1, 27 células, custo 5385)

```bash
elab run --run-id s003-run-002 --shard 05
git add results/s003/s003-run-002
git commit -m "run(s003): s003-run-002 shard 05 (lab-c)"
git pull --rebase && git push
```

### lab-c · passo 3: shard 07 (prioridade 2, 5 células, custo 542)

```bash
elab run --run-id s003-run-002 --shard 07
git add results/s003/s003-run-002
git commit -m "run(s003): s003-run-002 shard 07 (lab-c)"
git pull --rebase && git push
```
