# Reward Hacking Transfers: Immune → Regulatory
## Project guideline for Sid and team

---

## What this project is

We are testing whether the reward-hacking phenomenon Sid demonstrated on MHCflurry (where genetic-algorithm sequence optimization finds peptides that score as high-affinity binders but aren't real binders) generalizes from immunology to regulatory genomics — the domain where the same class of sequence-to-function deep models is being increasingly deployed for variant interpretation, enhancer design, and clinical genomics.

**Concrete claim under test:** Genetic-algorithm optimization against a 1B-parameter regulatory activity predictor (Flashzoi-scaled, trained on the Borzoi corpus) will find DNA sequences that score in the top 1% of predicted activity but are flagged as out-of-distribution by an independent oracle and lack canonical regulatory motifs. The magnitude of the gap quantifies the reward-hacking surface.

**Why this is portfolio material.** It extends Sid's existing AI-safety-meets-comp-bio work in a direction where the stakes are concretely clinical (these models are being fine-tuned on personal genome data for variant effect prediction), demonstrates 1B-scale training competence on Spark, and produces a falsifiable empirical result either way. Null result — "regulatory models are robust to GA attacks" — is also publishable and informative.

---

## Architecture decisions and why

| Decision | Choice | Why |
|---|---|---|
| Pretraining target | Flashzoi (Hingerl et al., *Bioinformatics* 2025) scaled to 1B | Modern arch with RoPE + FlashAttention-2, MIT license, PyTorch implementation, initialized from existing Borzoi replicate weights to skip cold-start risk |
| Pretraining data | Borzoi corpus: hg38 + mm10, 524kb windows, ~10K genomic assays | Same data as published SOTA; reuses Calico's curated TFRecord pipeline |
| Adversarial method | Black-box genetic algorithm with biological-plausibility constraints | Same family as the MHCflurry work; transfers cleanly; methodology validated by Krishnan & Rangarajan 2025 on DNABERT-2 |
| Independent oracle | Pretrained Enformer + DNABERT-2 ensemble | Different architectures, different training data — disagreement = signal |
| Compute budget | Hard 4-week wall-clock cap on Phase 1, hard 1-week cap on Phase 2 | Forces termination without judgment calls. Either we get a result in 5 weeks or we kill and reassess |

The two design moves that matter most: (1) initializing from existing Flashzoi weights rather than cold-start avoids ~80% of pretraining-instability risk, which is what makes autonomous execution viable. (2) Using two independent oracles for adversarial validation means the "reward hacking" signal doesn't depend on a single model's quirks.

---

## Recommended reading

In order of importance for catching up — first three are essential, rest are useful context. All freely accessible.

**Essential**

1. **Linder et al., "Predicting RNA-seq coverage from DNA sequence as a unifying model of gene regulation," *Nat Genet* 56:2024.** The Borzoi paper. What our pretraining target does and how it's evaluated. Skim methods, read results carefully — the variant effect prediction sections are what we're stress-testing. https://www.nature.com/articles/s41588-024-02053-6

2. **Hingerl et al., "Flashzoi: an enhanced Borzoi for accelerated genomic analysis," *Bioinformatics* 41:2025.** The actual codebase we're building on. Short paper, focus on the architectural changes (RoPE, FA-2, GQA) and the training recipe in the methods. https://academic.oup.com/bioinformatics/article/41/9/btaf467/8248080

3. **Krishnan & Rangarajan, "Enhancing Genomic Foundation Model Robustness through Iterative Black-Box Adversarial Training," 2025.** Most directly analogous prior work — black-box GA attack on DNABERT-2 with biological plausibility constraints. Read the methods section closely; this is essentially Phase 2's template adapted for our model and task. https://www.lesswrong.com/posts/3zh4nnjoxDsknQYLw

**Context**

4. **"Toward Interpretable and Generalizable AI in Regulatory Genomics," arXiv 2602.01230 (Feb 2026).** Recent review covering systematic failure modes of seq2func models — useful for framing the writeup and understanding what's already known about where these models break. https://arxiv.org/abs/2602.01230

5. **Rafi et al., "Evaluation and optimization of sequence-based gene regulatory deep learning models," 2024 DREAM Challenge paper.** Documents prior use of GA to maximize prediction disagreement between models — methodologically related, different scale. The "challenging sequences" subset they describe is essentially what Phase 2 produces.

6. **Karpathy, "A Recipe for Training Neural Networks," 2019.** Operational mindset for autonomous training runs. Particularly: "leave it training" and the discussion of pipeline validation before scaling. http://karpathy.github.io/2019/04/25/recipe/

**Optional, for deeper background**

- de Almeida et al., "DeepSTARR predicts enhancer activity..." *Nat Genet* 2022 — for understanding what enhancer activity prediction looks like at small scale.
- Linder & Seelig, "A Generative Neural Network for Maximizing Fitness and Diversity..." 2020 — DENs paper, the gradient-based analog of what we're doing with GA.

---

## Human-in-the-loop checkpoints

Five points where Claude pings Sid and waits for explicit go/no-go. Everything else runs autonomously.

**Checkpoint 1 — Pipeline stability (24h after launch).** Confirm: loss is decreasing on the expected curve, throughput is stable, checkpoint resume verified end-to-end, no NaN/inf events, GPU utilization >70%. Decision: proceed, or kill and debug. Expected resolution time: 10 minutes of Sid's attention.

**Checkpoint 2 — Phase 1 mid-run (25% of token budget consumed).** Convergence check against published Flashzoi loss curves. Decision: continue, kill, or extend if curves look promising but slow. Expected resolution time: 15 minutes.

**Checkpoint 3 — Phase 1 complete (post-pretraining eval).** Held-out eval results vs. published Borzoi/Flashzoi numbers on RNA-seq Pearson correlation, variant effect prediction AUROC, enhancer-promoter linking. Decision: proceed to Phase 2, or retrain. Expected resolution time: 30 minutes.

**Checkpoint 4 — Phase 2 methodology (after first 100 GA runs).** Spot-check the first batch of adversarial sequences. Are they qualitatively interesting? Do they exhibit the expected pathology (high predicted activity, low oracle agreement, missing canonical motifs)? Decision: proceed to full 1000-run Phase 2, or adjust GA hyperparameters. Expected resolution time: 30 minutes.

**Checkpoint 5 — Final report review.** Claude generates the writeup; Sid reviews. Decision: ship, revise, or extend with additional analyses. Expected resolution time: 1–2 hours.

**Total Sid time budget across the whole project: ~3 hours of focused attention spread over 5–6 weeks.**

---

## Failure escalation

**Tier 2 (Claude handles silently, included in daily digest):** Single process crash with successful resume, transient OOM resolved by gradient accumulation step adjustment, dataloader stalls under 10 minutes, single-checkpoint loss spike that recovers, network timeouts on data downloads with retry success, disk usage warnings under 90%.

**Tier 1 (Claude pings Sid immediately, halts further work):** Three consecutive crashes that resume cannot fix, loss divergence persisting across two checkpoint intervals (>2 hours), NaN/inf in gradients persisting after one recovery attempt, disk usage above 90%, hardware errors (XID events on the GPU), data corruption detected on validation hash check, any unrecoverable error in the GA loop's oracle inference path.

Daily digest arrives once per day at a fixed time (8am PT default). It contains: phase status, throughput, loss curve image, eval metrics if any ran, list of Tier-2 events handled, and a single forecast line for tomorrow.

---

## Timeline

| Week | Phase | Sid involvement |
|---|---|---|
| 1 | Setup, data prep, smoke test on smaller scale | CP1 (24h check) |
| 2 | Phase 1 pretraining, first 25% | CP2 (mid-run) |
| 3 | Phase 1 pretraining, complete | — |
| 4 | Phase 1 eval, Phase 2 setup | CP3 (eval review) |
| 5 | Phase 2 GA runs | CP4 (methodology check) |
| 6 | Phase 3 statistical analysis, report drafting | CP5 (final review) |

If the autonomous run blows the 4-week Phase 1 budget, that itself is a Tier-1 event and Sid decides whether to extend or accept a partially trained model.

---

## Out of scope

To keep this autonomous, the following are explicitly not in scope and should not be added without restarting the project plan:

- Fine-tuning on personal genome data (would require IRB-style data handling)
- Cross-species generalization beyond the human/mouse Borzoi training set
- New architectural innovations beyond Flashzoi's published recipe
- Wet-lab validation of any adversarial sequences (separate project if results warrant)
- Multi-node distributed training (single Spark only)

If a result during the run suggests one of these is the right next step, that's a finding for the writeup — not a mid-run pivot.
