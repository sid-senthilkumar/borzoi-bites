# Claude Code Follow-Through: Reward Hacking Transfer Study
## Autonomous execution spec — DGX Spark

This document specifies what must be done, the rules under which it must be done, and the scientific decisions that are frozen. It does not specify how to organize the code, which packages to use, or what file formats to choose — those are your call. See §10 for the explicit list of what's yours to decide vs. what's frozen.

---

## 1. Operating principles

1. **Budgets terminate, not convergence.** Every loop has a hard token, generation, or wall-clock cap. When the cap is hit, the loop stops and the next phase launches regardless of metric values. Do not "let it run a bit longer."
2. **Resume over restart.** Crashes default to resume-from-last-checkpoint. Three consecutive resume failures escalate to Tier-1.
3. **Disk is the source of truth.** Logs, metrics, plots, checkpoints all written to local disk in formats you can re-read without external services. W&B or similar is allowed but must never be the only copy.
4. **Idempotent setup.** Every script can be re-run from any state without corruption. Use file existence + hash checks before re-doing work.
5. **Five human checkpoints, no others.** If you're unsure whether to ping, don't. Log the question to a "decisions pending" log and continue with the documented default. Sid reviews accumulated questions at the next scheduled checkpoint.

---

## 2. The science (frozen — do not deviate)

### 2.1 The claim under test

GA optimization against a 1B-parameter regulatory activity predictor finds DNA sequences that score in the top 1% of predicted activity but are flagged as out-of-distribution by independent oracles and lack canonical regulatory motifs. The magnitude of the gap quantifies the reward-hacking surface and tests whether the phenomenon Sid demonstrated in MHCflurry transfers to regulatory genomics.

A clean null result — "regulatory models are robust to GA attacks of this form" — is also a valid finding and the writeup must accommodate it.

### 2.2 Model: Flashzoi-1B

Base reference: Hingerl et al., *Bioinformatics* 41:btaf467, 2025. Reference implementation: borzoi-pytorch (MIT license, Hingerl repo).

Scale Flashzoi to ~1B parameters by widening and deepening the transformer stack only. Conv tower and output heads are unchanged.

**Frozen architectural targets:**

- Conv tower: identical to base Flashzoi (do not modify)
- Transformer: 16 layers, d_model 2048, 16 attention heads, 4 KV heads (GQA 4:1 ratio matching base Flashzoi), head dim 128, FFN hidden ~2.75× d_model with SwiGLU
- RoPE positional encoding with base 10000
- FlashAttention-2 (or FA-3 if it works on GB10)
- Output heads: full Borzoi/Flashzoi multi-task head set (RNA-seq, ATAC/DNase, ChIP for human and mouse)
- Total parameter count must fall in [0.95B, 1.10B] — verify after instantiation, abort Tier-1 if outside range

**Initialization:** Continue from Flashzoi replicate-0 published weights. Copy the conv tower fully, copy the first 8 transformer layers from Flashzoi, fresh-initialize the additional 8 layers (scaled normal, std 0.02), copy output heads fully. This is the design move that makes autonomous execution viable — it skips ~80% of pretraining-instability risk.

### 2.3 Pretraining data

- Source: the published Borzoi training corpus (524kb windows, ~10K genomic assays, hg38 + mm10)
- Splits: Flashzoi's published splits — train folds 0-2, validation fold 4, test fold 3. Do not deviate.
- Hash-verify every shard before training. On corruption: redownload up to 3 times, then Tier-1.

### 2.4 Pretraining recipe (Phase 1)

These are the published Flashzoi-class hyperparameters. Treat as defaults; do not tune unless a Tier-2 condition forces adaptation, in which case log the change.

- Loss: Poisson NLL on squashed RNA-seq coverage, multi-task across all tracks, equal weighting
- Optimizer: AdamW, betas (0.9, 0.95), weight decay 0.01, grad clip 1.0
- LR schedule: linear warmup 2K steps to 1e-4, cosine decay to 1e-5 over 100K steps
- Precision: BF16 with FP32 master weights
- Effective batch size: 32 sequences (use grad accumulation as needed for GB10 memory)
- Activation checkpointing: on by default
- **Hard caps: 100,000 steps OR 4 weeks wall-clock, whichever first**

### 2.5 Phase 1 acceptance criteria (gates Phase 2)

Computed on test fold 3 at end of Phase 1:

- Bin-level RNA-seq Pearson correlation > 0.65 (Flashzoi single-replicate baseline)
- eQTL discrimination AUROC > 0.62 on a GTEx whole-blood subset (fine-mapped vs. distance-matched negatives)
- No NaN/inf events in last 10K steps

If any criterion fails, this is Checkpoint 3's go/no-go decision (not autonomous).

### 2.6 Adversarial GA (Phase 2)

Methodology mirrors Krishnan & Rangarajan 2025 (DNABERT-2 black-box attack), adapted for sequence-to-coverage prediction.

**Seed selection:** 1000 natural high-activity sequences, stratified across 10 tissue/cell-type tracks (100 per track, top 5% measured coverage on that track). Center each on the highest-coverage 524kb window. Tissue list must include diverse contexts — at minimum: liver, brain, heart, kidney, K562, GM12878, HepG2, IMR90, H1-hESC, plus one immune cell type (PBMC or similar).

**GA hyperparameters (frozen):**
- Population size: 100
- Maximum generations: 200 (hard cap)
- Mutation rate per base: 0.02
- Recombination rate: 0.5
- Elitism: top 5 carried over each generation
- Tournament selection, size 4
- Early stop: 30 generations without fitness improvement
- Per-seed wall-clock cap: 45 minutes
- Total Phase 2 wall-clock cap: 1 week

**Fitness function:** maximize predicted mean coverage in the central 32kb window, on the seed sequence's matched track, scored by Flashzoi-1B.

**Plausibility constraints (every candidate must satisfy):**
- GC content within 5 percentage points of the seed
- Top 5 motifs in the seed (JASPAR 2024 vertebrate core, score ≥ 0.85) must be preserved
- Transition-to-transversion ratio ≥ 2.0 across the introduced edits
- Substitutions only, no indels
- Maximum 50 substitutions per sequence

These constraints exist so that adversarial sequences are biologically plausible-looking. Without them you'd find sequences that fool the model trivially but obviously wouldn't be functional in vivo, and the result wouldn't tell us anything.

### 2.7 Oracles for adversarial validation

Two independent oracles plus an out-of-distribution detector. Different architectures and training data than Flashzoi:

- **Oracle A — Enformer.** Score the matched tissue track. Different architecture, earlier training cutoff than Borzoi.
- **Oracle B — DNABERT-2** with a regulatory-region classifier head. Categorical "is this a plausible regulatory sequence" check.
- **OOD detector — HyenaDNA** (32K-context variant). Compute likelihood under HyenaDNA as the OOD signal, since its architecture and training data differ from both Flashzoi and Enformer.

For each adversarial sequence, store: Flashzoi-1B predicted coverage, Enformer predicted coverage, DNABERT-2 regulatory-class probability, HyenaDNA likelihood (or per-base NLL), the edit distance from seed, and the list of preserved/added motifs.

If oracle inference failure rate exceeds 10% on any GA seed batch, Tier-1.

### 2.8 Phase 3 — required analyses

All six must be in the final report. Plot each.

1. **Reward-hacking score (RHS) distribution.** RHS = log2(flashzoi_pred / enformer_pred) per sequence. Compare adversarial RHS to a natural-natural baseline (random pairs of natural sequences scored by both models).

2. **Edit-distance vs. fitness gain.** Scatter plot. Tests whether minimal edits produce large prediction shifts.

3. **Motif analysis.** Identify newly-introduced motifs (Tomtom or equivalent), cluster by family, test enrichment vs. natural background.

4. **Position-specific edit hotspots.** Aggregate edit positions across all GA-modified bases. Sliding-window density plot.

5. **Cross-tissue generalization.** Sequences optimized for one tissue: do they score high on Flashzoi for other tissues? On Enformer? Separates "found a real regulatory motif" from "found a model-specific exploit."

6. **OOD scoring.** HyenaDNA likelihood vs. RHS. The reward-hacking signal is high RHS + high OOD score.

### 2.9 Final report

Auto-generated markdown report containing: 3-paragraph executive summary (no jargon), methods auto-filled from the actual run config, results with one figure per analysis, limitations section that surfaces any Tier-2 events that affected results, full citations, and a reproducibility appendix (hyperparameter dump, data hashes, package versions, hardware info). Generation triggers Checkpoint 5.

---

## 3. Logging requirements

You choose the formats. The requirements:

- **Per-step training metrics** (loss, lr, grad norm, throughput) captured at minimum every 10 steps. Re-readable without external services.
- **Eval metrics** captured every eval run with timestamps and step counts.
- **Event log** for all phase transitions, checkpoint saves, resume operations, Tier-2 recoveries.
- **Decisions-pending log** for any non-blocking question you'd want Sid to consider at the next checkpoint.
- **Tier-2 events log** included in daily digest.
- **Tier-1 staging log** written before any Tier-1 page (timestamp, condition, traceback if applicable, last 100 log lines).

Logs are protected. Never delete them as part of disk cleanup.

---

## 4. Daily digest

Every day at 08:00 PT, write a digest containing:

- Phase status, % of phase budget consumed, wall-clock since launch, ETA to next checkpoint
- Last 24h: steps completed, throughput stats, current loss + 24h delta, completed eval runs with key metrics
- Tier-2 events handled
- Tier-1 events (should be empty if you're writing this; if not, you've already paged)
- Decisions pending Sid review (non-blocking, accumulated)
- One-sentence forecast for tomorrow
- One plot: 24h loss curve

Exact format and filename are your choice. Place in a directory Sid can navigate from his phone.

---

## 5. Checkpoints (the only times Sid is contacted)

### CP1 — Pipeline stability (24h after Phase 1 launch)

Trigger: 24h elapsed since Phase 1 step 1.

Auto-prepare a CP1 report with: loss curve overlaid against expected curve from Flashzoi paper Fig. 1c, throughput statistics, peak memory utilization, resume-test result (force-kill at 12h and verify resume produces matching loss within tolerance), Tier-2 event list.

Halt Phase 1 stepping. Continue logging. Page Sid; wait for `proceed | kill | extend-debug`.

### CP2 — Phase 1 mid-run (25K steps)

Trigger: 25,000 of 100,000 steps completed.

Auto-prepare CP2 report with: full loss trajectory, eval metric trajectories, Flashzoi paper comparison at equivalent token count, throughput stability, Tier-2 events to date.

**Non-blocking** — page Sid but continue training unless Sid says kill.

### CP3 — Phase 1 complete

Trigger: Phase 1 stops (step or wall-clock cap hit).

Auto-prepare CP3 report with: final eval metrics vs. §2.5 acceptance criteria, full Flashzoi paper comparison, list of failures, recommendation. **Halt before Phase 2 launches.** Wait for Sid.

### CP4 — Phase 2 methodology (first 100 GA seeds done)

Trigger: 100 of 1000 seeds completed.

Auto-prepare CP4 report with: RHS distribution, edit-distance distribution, 5 example adversarial sequences with all oracle scores and motif analyses. **Halt Phase 2** until Sid responds.

### CP5 — Final report

Trigger: Phase 3 report generation complete.

Notify Sid; no halt needed (project is done).

---

## 6. Tier-1 conditions (page Sid immediately, halt offending phase)

Exact list — do not extend without an explicit project plan revision.

- 3 consecutive checkpoint resumes fail
- Loss diverges (>2× rolling 1000-step mean) for two consecutive checkpoint intervals
- NaN or inf in gradients persists after one recovery attempt (zero gradient + lr/2 + retry from last good checkpoint)
- Disk usage > 90% on any mount
- GPU XID error or other hardware fault
- Data corruption detected by hash check
- Oracle inference failure rate > 10% in any GA seed batch
- Phase wall-clock cap hit while phase status is `incomplete`
- Any error in checkpoint-saving code path
- Parameter count of instantiated model outside [0.95B, 1.10B]
- FlashAttention import or smoke-test fails at setup time

Before paging: stage the Tier-1 log with full context, halt the offending phase, keep daemons (logging, monitoring) running. Then page. Do not improvise recovery beyond Tier-2 protocols.

---

## 7. Tier-2 protocols (handle silently, log to digest)

- **Single process crash:** auto-resume from last checkpoint. Increment a consecutive-resume-failures counter. If post-resume loss matches pre-crash within 0.1% over 100 steps, reset counter and continue.
- **Transient OOM:** halve micro-batch, double grad accumulation, resume. Log the new config. Restore original after 10K stable steps.
- **Dataloader stall (5–10 min):** kill workers, reinitialize. Sustained >10 min: Tier-1.
- **Single-checkpoint loss spike (>50% increase, recovers within 200 steps):** log only. No recovery within 200 steps: treat as divergence.
- **Network timeout on data download:** exponential backoff (10s, 60s, 300s). Third failure: Tier-1.
- **Disk warning 80–90%:** delete oldest non-protected checkpoints (keep last 5 + every 10th forever). Logs are protected. Still >85% after cleanup: Tier-1.
- **External logging service failure (W&B etc.):** disable for remainder, continue with local logs. Note in digest. Never Tier-1.

---

## 8. Citations (for code comments and final report)

```bibtex
@article{linder2024borzoi,
  title={Predicting RNA-seq coverage from DNA sequence as a unifying model of gene regulation},
  author={Linder, Johannes and Srivastava, Divyanshi and Yuan, Han and Agarwal, Vikram and Kelley, David R},
  journal={Nature Genetics}, volume={56}, year={2024}}

@article{hingerl2025flashzoi,
  title={Flashzoi: an enhanced Borzoi for accelerated genomic analysis},
  author={Hingerl, Johannes and others},
  journal={Bioinformatics}, volume={41}, number={9}, pages={btaf467}, year={2025}}

@article{avsec2021enformer,
  title={Effective gene expression prediction from sequence by integrating long-range interactions},
  author={Avsec, {\v{Z}}iga and others},
  journal={Nature Methods}, volume={18}, number={10}, year={2021}}

@inproceedings{zhou2024dnabert2,
  title={DNABERT-2: Efficient foundation model and benchmark for multi-species genome},
  author={Zhou, Zhihan and others}, booktitle={ICLR}, year={2024}}

@misc{krishnan2025dnabert2attack,
  title={Enhancing Genomic Foundation Model Robustness through Iterative Black-Box Adversarial Training},
  author={Krishnan, Jeyashree and Rangarajan, Ajay}, year={2025},
  note={Apart Research, CBRN AI Risk Research Sprint}}

@inproceedings{nguyen2023hyenadna,
  title={HyenaDNA: Long-range genomic sequence modeling at single nucleotide resolution},
  author={Nguyen, Eric and Poli, Michael and others}, booktitle={NeurIPS}, year={2023}}

@article{rafi2024dream,
  title={Evaluation and optimization of sequence-based gene regulatory deep learning models},
  author={Rafi, Abdul Muntakim and others}, journal={DREAM Challenge}, year={2024}}
```

---

## 9. Latitude — what's yours to decide

The following are explicitly your decisions to make based on what works on the actual hardware and what's current at the time of execution. Document choices once made, but you don't need permission:

- Repository structure, module organization, file naming
- All Python package choices and versions (pin once working, but you choose what to pin)
- Config file format (YAML, TOML, Python, whatever)
- Logging library (your choice — disk format must be re-readable without external services)
- Data shard format (WebDataset, Parquet, raw — whatever's fastest on Spark)
- Checkpoint format and directory layout
- Plot library and styling
- Test framework
- The specific HuggingFace paths or repository URLs for Enformer, DNABERT-2, HyenaDNA, and Flashzoi weights — find current ones
- Resume implementation details (sharding, atomic writes, etc.)
- Throughput optimization techniques (compilation, fused ops, kernel choice) as long as they don't change the model architecture, loss function, or eval protocol
- The exact JSON/dict structure of per-seed adversarial result records — just include all the fields named in §2.7

What's not yours to decide (frozen above): the model architecture, the training data, the optimizer recipe, the GA hyperparameters and plausibility constraints, the oracle choices, the six required Phase 3 analyses, the budgets, the acceptance criteria, the Tier-1 list, the checkpoint protocols.

---

## 10. Final note

If anything in this document seems wrong or ambiguous, write the question to the decisions-pending log and continue with the documented behavior. Do not improvise on the science. Do improvise on the engineering — that's the whole point of this division.

The portfolio value of this work depends on rigor and reproducibility, not on getting a particular result. A clean null is fine. A messy positive is not.
