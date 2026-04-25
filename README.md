# Reward Hacking Transfer Study
### Does reward-hacking generalize from immunology to regulatory genomics?

**Project:** Train a 1B-parameter regulatory activity predictor (Flashzoi-1B on the Borzoi corpus), then run a black-box genetic algorithm against it to find DNA sequences that score in the top 1% of predicted activity but are flagged as out-of-distribution by independent oracles (Enformer + DNABERT-2).

Full specification: see `CLAUDE_FOLLOWTHROUGH.md` (uploaded). Guideline context: `GUIDELINE.md`.

---

## Quick start (on DGX Spark)

```bash
# 1. Deploy from your local machine (once SSH is open)
SSH_USER=ubuntu bash deploy.sh

# 2. On the Spark — setup environment (once)
bash setup.sh

# 3. Phase 1: pretrain
nohup bash run.sh --phase 1 > logs/run.log 2>&1 &

# 4. Phase 2: GA attack (after CP3 go-ahead)
bash run.sh --phase 2

# 5. Phase 3: analysis + report
bash run.sh --phase 3
```

## SSH connection

```
Host:     spark.danger.tech  (71.198.69.80)
Key:      ~/.ssh/dgx_spark
Config:   ~/.ssh/config  (alias: dgx-spark)
```
Port 22 is currently unreachable from this cloud environment — likely a firewall
rule blocking inbound SSH from non-whitelisted IPs. To unblock:
- Add this machine's egress IP to your Spark's firewall allowlist, **or**
- Run `ssh-copy-id -i ~/.ssh/dgx_spark.pub ubuntu@spark.danger.tech` once reachable,
  then use `bash deploy.sh`.

Public key to authorize on Spark:
```
ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIO2VVhyEdfnrmHqdJAQgxu9Oo9scCbGEhxw3c94fB8fe claude-code@borzoi-bites
```


## Repository layout

```
├── configs/           # All hyperparameters (source of truth)
├── src/
│   ├── model/         # Flashzoi-1B PyTorch
│   ├── training/      # train loop, dataloader, checkpointing, tier escalation
│   ├── eval/          # held-out metrics (Pearson, eQTL AUROC)
│   ├── attack/        # genetic algorithm + seed sampler
│   ├── oracle/        # Enformer, DNABERT-2, HyenaDNA wrappers
│   └── analysis/      # stats, plots, final report generator
├── daily_digest.py    # 08:00 PT digest (cron-registered by run.sh)
├── setup.sh           # one-time env setup on Spark
├── run.sh             # phase orchestrator (phases 1/2/3)
└── deploy.sh          # rsync + ssh setup from local machine
```

## Checkpoints (the 5 times Sid is contacted)

| CP | Trigger | Blocking? |
|----|---------|-----------|
| 1  | 24h after Phase 1 launch | Yes — halt until go/kill |
| 2  | 25 000 steps completed | No — training continues |
| 3  | Phase 1 complete | Yes — halt before Phase 2 |
| 4  | First 100 GA seeds done | Yes — halt Phase 2 |
| 5  | Final report generated | No — done |
