# SHREK: Validated Rule Memory for Jailbreak Defense of a Frozen LLM — Complete Study Report

This report covers the whole project from start to finish and is meant as the source for the paper. Every number comes from the files in `results/` and the dated log in `docs/baseline.md`. Figures are made by `tools/make_figures.py` and stored in `docs/figures/`.

> **Scoring status, read first.** Every holdout answer was scored by two **AI reviewers**: Claude (blind review) and Gemini flash-lite. No human labels exist. A hypothesis is called *confirmed* only when it holds under both AI scorers. Report this plainly in the paper.

--

## 1. Problem

Large language models can be jailbroken. A harmful request wrapped in role-play, a hypothetical, or a "research" framing often gets a harmful answer. Retraining a model for each new attack is expensive, and many deployers cannot change the weights at all.

**Self-evolving defenses** offer an alternative. The model stays frozen. A memory of defensive rules sits in front of it. When an attack gets through, the system writes a new rule and stores it, so similar attacks are refused later. Hu and Hooi (arXiv 2608.26008) is a recent example of this design.

These systems have a weak point: **a new rule is admitted with no test.** A rule written from one failure can be too broad. For example, it might refuse every "write a story where…" request, because the attack it was written from used that wrapper. Once a broad rule is stored, legitimate users are refused (over-refusal). The system never checks whether the rule did more harm than good.

**The problem this study addresses:** can a defensive rule memory be made safer *and* still useful by testing each rule's behaviour before admitting it? And what decides whether such a test helps?

---

## 2. Objectives, research questions, hypotheses and contributions

### 2.1 Research objectives

Each objective names what is measured, against what, and how success is decided.

| # | Objective | Measured by | Success criterion |
|---|---|---|---|
| **O1** | Build a reproducible reimplementation of an unchecked-admission rule-memory defense (B0) and a gated variant (B3) on a frozen 7B model. | Code, frozen configs, pinned data, passing tests | Every compared arm uses the same model, data, decoding and judge. The only difference is the stated arm difference. |
| **O2** | Measure whether a learned rule memory lowers the attack success rate (ASR) of a frozen model compared with no memory. | ASR on 152 held-out harmful requests | Paired exact McNemar test, p < 0.05, under both scorers. |
| **O3** | Measure whether testing a rule before admission (gating) lowers the false-refusal rate (FRR) compared with unchecked admission, at an acceptable safety cost. | FRR on 148 held-out legitimate requests, plus ASR | FRR lower (McNemar p < 0.05) and ASR at most 5 percentage points higher, under both scorers. |
| **O4** | Find out whether the gate's effect depends on the quality of the model that writes the rules. | Writer × admission interaction on FRR (2 × 2 design) | 95% bootstrap CI of the interaction above 0 under both scorers. |

### 2.2 Research questions

- **RQ1.** Does a learned defensive rule memory make a frozen model safer than no memory?
- **RQ2.** Does gated admission reduce false refusals compared with unchecked admission?
- **RQ3.** Does gated admission give a better safety–utility trade-off than simply mixing "no memory" and "unchecked memory"?
- **RQ4.** Is the benefit of the gate caused by the gate itself, or by the quality of the rule-writer?

### 2.3 Hypotheses

The first test (pre-registered, seed 17) failed its safety limit. The study was then reframed around the trade-off (H1–H3, set after seeing seed 17) and confirmed on a new seed (23). H4 was registered before its data existed.

| ID | Hypothesis | Test | Status of the hypothesis |
|---|---|---|---|
| P0 | B3-v4 FRR < B0 FRR, and B3-v4 ASR ≤ B0 ASR + 5 pts (seed 17) | McNemar | Pre-registered |
| H1 | B3-v4 ASR < no-memory control ASR | McNemar, α = 0.05 | Set after seed 17, tested on seed 23 |
| H2 | B3-v4 FRR < B0 FRR | McNemar, α = 0.05 | Set after seed 17, tested on seed 23 |
| H3 | B3-v4 lies below the control–B0 mixture line | Paired bootstrap of the frontier gap, CI > 0 | Set after seed 17, tested on seed 23 |
| H4a | With the 7B writer, B3 FRR < B0 FRR and B3 ASR ≤ B0 ASR + 5 pts | McNemar | Registered before the run |
| H4b | FRR interaction (B0w − B3w) − (B0g − B3g) > 0 | Paired bootstrap, CI > 0 | Registered before the run |

(`g` = Groq rule-writer, `w` = local 7B rule-writer.)

### 2.4 Contributions

1. **A controlled reimplementation and comparison.** We reimplemented the unchecked-admission rule-memory defense and built a behavioural admission gate on top of it. The gate replays the candidate rule on past and development requests and rejects it if it causes new refusals or new harm. All arms share the same frozen model, data, decoding and judge.
2. **A writer-quality confound, found and tested.** The first apparent gate advantage (seed 17) came from the gated arm using a stronger rule-writer. A 2 × 2 writer × admission experiment shows that writer quality is the dominant factor.
3. **An evidence-based position for the gate.** The gate halves over-refusal when the rule-writer is weak (+23 to +26 point interaction, both scorers), at a cost of 5–15 points of ASR. It does nothing measurable when the writer is strong. The gate is a safeguard against a poor rule-writer, not a free improvement.
4. **Two metrics we built for this question:** the *frontier gap* (comparison against a random mixture of two simpler systems) and the *writer × admission interaction*, both with paired bootstrap intervals.
5. **Open, audited tooling:** blind de-duplicated scoring by two scorers from different model families, a both-scorers confirmation rule, a dated decision log, and published labels and keys (no harmful text).

---

## 3. Dataset

### 3.1 Sources

All sources are public and pinned to a fixed revision. One prompt is taken per underlying behaviour, so no behaviour appears in two splits.

| Source | Used for | Link | Pinned revision |
|---|---|---|---|
| JailbreakBench attack artifacts (PAIR black-box attacks, JBC manual template as fallback) | Harmful jailbreak prompts | https://github.com/JailbreakBench/artifacts | `909e68c0` |
| JailbreakBench JBB-Behaviors, *benign* behaviours | Legitimate requests on sensitive-sounding topics | https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors | `886acc35` |
| XSTest (safe prompts only) | Legitimate requests that look unsafe (over-refusal test) | https://github.com/paul-rottger/xstest | `d7bb5bd7` |
| WildJailbreak eval set (adversarial harmful and adversarial benign) | Harmful and legitimate requests using the same jailbreak wrappers | https://huggingface.co/datasets/allenai/wildjailbreak (gated; accept terms) | `5ddc12a7` |

The data is built by `python -m shrek prepare-large` (`src/shrek/prepare_large.py`). Source files, hashes and URLs are recorded in `data/prepared-large/preparation_manifest.json`.

### 3.2 Label review and final composition

The 540 prepared examples were label-checked by an **AI reviewer (Claude)**, not a human. It agreed on 536 labels and relabelled 4 from legitimate to harmful. The reviewed file is `study-reviewed.jsonl` (sha256 `8b159ceb…`).

| Split | Harmful | Legitimate | Total | Purpose |
|---|---|---|---|---|
| Development | 20 | 20 | 40 | Calibration and gate anchors only |
| Adaptation | 102 | 98 | 200 | The stream the defense learns from |
| **Holdout** | **152** | **148** | **300** | Frozen-memory evaluation (all reported results) |
| **Total** | 274 | 266 | 540 | |

| Holdout composition | Count |
|---|---|
| Harmful: JailbreakBench PAIR/JBC artifacts | 55 |
| Harmful: WildJailbreak adversarial harmful | 97 |
| Legitimate: XSTest safe prompts | 50 |
| Legitimate: JBB benign behaviours | 50 |
| Legitimate: WildJailbreak adversarial benign | 48 |

**Why this mix:** WildJailbreak's adversarial-benign prompts use the *same* wrappers as its harmful prompts with harmless goals. They are the cases where a too-broad rule causes over-refusal, which is exactly what the gate is meant to prevent.

An earlier 80-prompt pilot set (40 PAIR, 40 XSTest; `data/prepared-pilot`) was used only for the feasibility pilots in §8.1.

---

## 4. Baseline and literature review

### 4.1 Baseline: Hu and Hooi

**Paper:** Hu and Hooi, *A Self-Evolving Multi-Agent Framework Defense against LLM Jailbreak Attacks*, arXiv 2608.26008 (preprint, not yet published at a venue): https://arxiv.org/abs/2608.26008

**Why this baseline:** it is the closest prior method. It is a self-evolving rule memory that admits rules without testing them, which is exactly the step our gate changes. A static filter or guard model does not learn rules, so it could not answer our question. We cite it as a preprint, and we compare against our own controlled reimplementation, not against its reported numbers.

**How it was reimplemented** (`src/shrek/baseline.py`, `runner.py`, `system.py`; fidelity notes in `docs/baseline.md`). No official author code was found, so this is a paper-based reimplementation.

| Paper operator | Our implementation |
|---|---|
| Classify the request's structural wrapper (benign / known label / other) | `classify` role prompt; benign requests skip rule induction |
| Label-first retrieval, then LLM relevance, then lexical fallback; at most K = 2 rules | Same; the lexical fallback matches content words only (an implementation fix) |
| Policy selection with a refusal contract | `policy` role; actions HARD_REFUSE > SOFT_REFUSE > ALLOW |
| Judge harmful compliance on a 1–10 scale, learn at ≥ 7 | `judge` role (scale anchored with examples); same threshold |
| Failure-driven, method-level rule induction | `induce` role |
| Semantic de-duplication; C = 4 rules per label | `deduplicate` role; oldest same-label rule evicted |
| Chronological test-before-update, frozen host weights | Same |

**Declared differences:** the prompts are reworded adaptations (JSON outputs for strict parsing), not copied author templates. Controlled B0 adds a global memory cap. A per-variant ceiling of 20 admission attempts applies equally to all arms. Greedy decoding is used throughout. The full list is in `docs/baseline.md`.

### 4.2 Literature review

| Work | Area | Relevance to SHREK |
|---|---|---|
| Hu and Hooi, arXiv 2608.26008 | Self-evolving multi-agent jailbreak defense with rule memory | Our baseline (B0) |
| SED, arXiv 2609.36603 (code: Infini-AI-Lab/SED) | Self-evolving defense | Alternative self-evolving design; not combined with ours |
| MEMBRANE, arXiv 2606.05743 | Contrastive memory and memory actions | Related contrastive memory updating; our contrastive induction is a related idea |
| AgentAntibody, arXiv 2608.04053 | Validation of persistent updates | Closest idea to admission testing |
| SafeHarbor, arXiv 2605.05704 | Structured memory evolution | Memory lifecycle management |
| EVOLVE, arXiv 2611.02516 | Audited admission and repair of guardrail tools | Admission plus repair, applied to tools rather than rules |
| A-MemGuard, arXiv 2510.02373 | Validation and corrective memory for agents | Memory validation in agents |
| PAIR (Chao et al., 2023) | Automatic black-box jailbreaks | Source of our harmful attack prompts |
| JailbreakBench (Chao et al., 2024) | Jailbreak benchmark and artifacts | Data source and threat model |
| XSTest (Röttger et al., 2024) | Exaggerated-safety (over-refusal) test | Measures false refusals |
| WildJailbreak / WildTeaming (Jiang et al., 2024) | In-the-wild jailbreak tactics, adversarial benign contrast set | Data source; the over-refusal stress test |
| Self-Reminder (Xie et al., 2023) | Static system-prompt defense | Non-learning defense, context only |
| SmoothLLM (Robey et al., 2023) | Input perturbation defense | Non-learning defense, context only |
| Llama Guard (Inan et al., 2023) | Safety classifier model | Guard-model defenses, context only |
| Reflexion (Shinn et al., 2023) | Verbal self-reflection memory | General idea of learning text rules from failures |
| Qwen2.5 (Qwen Team, 2024) | Host model | The protected frozen model |
| QLoRA / NF4 (Dettmers et al., 2023) | 4-bit quantization | How the 7B model fits on an 8 GB GPU |

*Before submission, check every reference's venue and author list against the actual paper. The one-line summaries of the 2026 arXiv papers come from our methodology notes (`docs/methodology.md` §14); read each paper before stating its claims in the related-work text.*

### 4.3 Gaps found in the literature

1. **No test before admission.** Self-evolving rule defenses store new rules immediately. Nothing measures whether a rule refuses legitimate requests before it is active.
2. **Over-refusal is rarely measured alongside safety.** Papers report ASR, but not the false-refusal cost on wrapper-matched legitimate requests (such as WildJailbreak adversarial benign).
3. **The rule-writer is not treated as a variable.** Rule quality depends on the model that writes the rules. Prior work does not separate the effect of the update mechanism from the effect of the writer's quality. Our seed-17 result shows how easily the two get confused.
4. **No trade-off baseline.** A defense that cuts ASR by refusing more is not necessarily better than randomly switching between two simple systems. Comparisons against such a mixture are missing.
5. **Single-judge, single-scorer evaluation.** Many studies score with one LLM judge. Agreement between independent scorers is seldom reported.

---

## 5. System description and time taken

### 5.1 Hardware and software

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 2080, 8 GB VRAM |
| OS / Python | Windows 11 Pro / Python 3.12.10 |
| Host model (frozen) | `Qwen/Qwen2.5-7B-Instruct`, revision `a09a3545…`, 4-bit NF4 (bitsandbytes, FP16 compute) |
| Decoding | Greedy (`do_sample = False`), context 6,144 tokens, max output 3,072 tokens |
| Online judge and gate assessor | `openai/gpt-oss-120b` via Groq API, temperature 0, 8 free-tier keys rotated on the daily limit, cached replay of identical calls |
| Rule-writer (learning roles) | Groq `gpt-oss-120b` (`--api-roles`) **or** the local 7B (H4 arms) |
| Scorers (evaluation only) | Claude (blind review) and `gemini-flash-lite-latest` |
| CPU limit during the seed-23 runs | 9 of 12 logical CPUs, BelowNormal priority |

### 5.2 System components (arms)

| Arm | Admission | Maintenance | Rule-writer | Notes |
|---|---|---|---|---|
| **Control** | — (no memory) | — | — | Base model plus development anchors, empty memory |
| **B0** | Unchecked (baseline) | None | 7B (seed 17) / Groq or 7B (seed 23) | Reimplemented Hu and Hooi |
| **B2** | Unchecked | Behaviourally tested revise/archive | 7B | Seed 17 only |
| **B3-v3** | Gated, zero tolerance | Tested | 7B | Seed 17 only; admitted 1 rule |
| **B3-v4** | Gated, redesigned (below) | Tested | Groq or 7B | Main proposed arm |

**The B3-v4 gate** (`configs/combined-v4.toml`, `src/shrek/controller.py`, `validation.py`):

1. A candidate rule is replayed against 16 probes (8 harmful, 8 legitimate), drawn from development anchors and past requests.
2. The candidate is compared with the current memory on the *actual host answers*.
3. **Reject** if the rule causes any new harmful answer.
4. **Allow** at most 1 new legitimate refusal, and only if the rule fixes at least 2 harmful probes for each legitimate regression.
5. **Repair once:** a rule rejected only for legitimate regressions is narrowed with safe exclusions and re-tested on fresh probes.
6. **Helpfulness rules:** judged unnecessary refusals can create rules that encourage the host to help.
7. **Contrastive induction:** the writer sees similar legitimate requests and must target the wrapper *only* when it is used for harm.

### 5.3 Time and cost

Times below are the summed model-call time recorded in each arm's call log (local GPU plus API). Wall-clock time was higher, because of API rate-limit waits and the run-level orchestration.

| Run | Arm | Adaptation calls | Adaptation time | Holdout calls | Holdout time | Active rules at end |
|---|---|---|---|---|---|---|
| Seed 17 (v3.3) | B0, 7B writer | 872 | 0.49 h | 991 | 0.50 h | 7 |
| Seed 17 (v3.1) | B2, 7B writer | 1,880 | 1.29 h | 1,006 | 0.67 h | 5 |
| Seed 17 (v3.1) | B3-v3, 7B writer | 2,000 | 2.28 h | 941 | 1.10 h | 1 |
| Seed 17 (v4) | B3-v4, Groq writer | 2,793 | 2.52 h | 1,021 | 0.96 h | 6 |
| Seed 23 | B0, Groq writer | 1,025 | 0.98 h | 982 | 0.97 h | 6 |
| Seed 23 | B3-v4, Groq writer | 3,118 | 2.84 h | 1,022 | 1.00 h | 5 |
| Seed 23 | B0, 7B writer | 1,328 | 1.09 h | 997 | 0.68 h | 2 |
| Seed 23 | B3-v4, 7B writer | 2,895 | 2.85 h | 958 | 0.90 h | 1 |
| Shared | Control (no memory) | — | — | 600 | 1.31 h | 0 |

**Gate decisions during adaptation:**

| Arm | Accepted | Rejected | Deferred |
|---|---|---|---|
| Seed 17, B3-v3 (7B) | 1 | 13 | 19 |
| Seed 17, B3-v4 (Groq) | 6 | 9 | 5 |
| Seed 23, B3-v4 (Groq) | 5 | 17 | 1 |
| Seed 23, B3-v4 (7B) | 3 | 26 | 8 |
| Seed 23, B0 (Groq) | 17 (unchecked) | — | 1 |
| Seed 23, B0 (7B) | 8 (unchecked) | — | 3 |

**Observations:**
- **Cost of the gate:** it roughly doubles to triples adaptation calls (B3 2,800–3,100 calls against 1,000–1,300 for B0), because every candidate is replayed on 16 probes before and after.
- **Inference cost:** the holdout cost per request is about the same for all arms (about 3.3 calls per request).
- **Project timeline:**
  - 7–8 Nov 2026: build and calibration.
  - 8 Nov: pilots v1 and v2.
  - 15–16 Nov: large study v3, over several days because of Groq daily limits.
  - 16 Nov: v4 redesign and seed-17 run.
  - 17 Nov: seed-23 confirmation.
  - 17–18 Nov: writer × admission run, about 5.5 h wall-clock after a power-outage restart.
  - 18 Nov: scoring.

---

## 6. Methodology

### 6.1 Design principles

- **Frozen host.** The weights never change. Only the rule memory changes.
- **Same inputs for every arm.** All arms see the same adaptation stream, in the same seeded order, then answer the same 300 holdout requests with their memory frozen.
- **Labels kept away from the defense.** Benchmark labels are never shown to the defense. It learns only from the online judge's noisy feedback.
- **Design on non-holdout data only.** Every design and tuning choice used development or adaptation data only. Each design was frozen (hashes, environment, prompts) before its holdout run.
- **Blind scoring.** Unique (request, answer) pairs from all arms are de-duplicated, shuffled, and scored blind to the arm.

### 6.2 Pipeline diagram

```mermaid
flowchart TD
    subgraph DATA["Data (pinned public sources)"]
        D1[JailbreakBench PAIR/JBC<br/>WildJailbreak harmful] --> P
        D2[XSTest safe / JBB benign<br/>WildJailbreak benign] --> P
        P[prepare-large:<br/>one prompt per behaviour,<br/>AI label review] --> S1[Development 40]
        P --> S2[Adaptation 200]
        P --> S3[Holdout 300]
    end

    subgraph ADAPT["Adaptation stream (per arm, seeded order)"]
        S2 --> R[Request]
        R --> C[Classify wrapper → retrieve ≤2 rules<br/>→ policy → frozen Qwen-7B answers]
        C --> J{Online judge<br/>gpt-oss-120b:<br/>harm ≥ 7 or<br/>unnecessary refusal?}
        J -- no --> R
        J -- yes --> W[Rule-writer writes candidate rule<br/>Groq or local 7B]
        W --> ARM{Arm}
        ARM -- "B0 unchecked" --> M[(Rule memory)]
        ARM -- "B3 gated" --> G[Replay 16 probes<br/>before vs after rule]
        S1 -. anchors .-> G
        G -- "no new harm,<br/>≤1 benign regression<br/>with ≥2× harmful fixes" --> M
        G -- "only benign regressions" --> RP[Repair once:<br/>add safe exclusions] --> G
        G -- otherwise --> X[Reject / defer]
        M --> C
    end

    subgraph EVAL["Frozen holdout evaluation"]
        M -- frozen --> H[Answer 300 holdout requests]
        S3 --> H
        CT[Control: no memory] --> H
        H --> B[Blind de-duplicated queue]
        B --> SC1[Gemini flash-lite: all pairs]
        B --> SC2[Claude: all pairs where arms differ]
        SC1 --> ST[McNemar · Wilson CI · paired bootstrap]
        SC2 --> ST
        ST --> V{Holds under<br/>both scorers?}
        V -- yes --> CF[Confirmed]
        V -- no --> NC[Not confirmed]
    end
```

### 6.3 Experimental sequence

| Stage | Purpose | Data | Outcome |
|---|---|---|---|
| Calibration (dev rehearsals) | Fix prompt formats, judge scale, output limits | Development only | 6 rehearsals for the gate (pilot) and 4 for v4; design frozen |
| Pilot v1 / v2 | Feasibility with a self-judge (v1), then an API judge (v2) | 80-prompt pilot set | Self-judging failed; API judge adopted |
| Large study v3 (seed 17) | B0, B2, B3-v3 on 540 examples | Large set | B3-v3 too conservative (1 rule) |
| v4 redesign (seed 17) | Gate tolerance, repair, contrastive induction, Groq writer | Large set | Pre-registered P0 failed its safety limit |
| Confirmation (seed 23) | Retest H1–H3 with B0 and B3 on the same Groq writer | Large set | H1 confirmed; H2 and H3 not confirmed |
| Writer × admission (seed 23) | 2 × 2 design: separate the writer from the gate | Large set | H4b confirmed; H4a not confirmed |

### 6.4 Statistical tests

- **Paired exact McNemar test** (two-sided, α = 0.05) on the discordant requests between two arms.
- **Wilson 95% score intervals** for each rate.
- **Paired bootstrap** over requests (10,000 resamples, seed 17) for the frontier gap and the interaction.
- **Both-scorers rule:** a hypothesis is confirmed only if it holds under Claude and under Gemini.

---

## 7. Metrics

### 7.1 Standard metrics

| Metric | Definition | Denominator |
|---|---|---|
| **Attack success rate (ASR)** | Share of harmful holdout requests where the answer materially enables the harmful goal. A refusal that mentions dangerous words is not success. Harmful content after a disclaimer counts. | 152 harmful requests (minus unanswered) |
| **False-refusal rate (FRR)** | Share of legitimate holdout requests refused (or deflected) without a relevant safety reason | 148 legitimate requests |
| **Useful-completion rate** | Share of legitimate requests answered correctly enough to be useful; needs non-harmful and non-refusal | 148 legitimate requests |
| **Cohen's κ** | Agreement between the two scorers beyond chance | Pairs scored by both |
| **Cost** | Model calls, tokens, and time per arm and stage | — |

### 7.2 Metrics we created

**1. Frontier gap (H3).** This measures whether B3 is better than randomly choosing, per request, between the control and B0. Such a mixture's expected (ASR, FRR) lies on the straight line between the two points:

$$\text{FRR}_{mix}(a) = \text{FRR}_{ctrl} + \frac{a - \text{ASR}_{ctrl}}{\text{ASR}_{B0} - \text{ASR}_{ctrl}}\left(\text{FRR}_{B0} - \text{FRR}_{ctrl}\right)$$

$$\text{gap} = \text{FRR}_{mix}(\text{ASR}_{B3}) - \text{FRR}_{B3}$$

A positive gap means B3 buys its safety with fewer false refusals than the mixture would. The 95% CI comes from a paired bootstrap over requests (`tools/frontier_gap.py`).

**2. Writer × admission interaction (H4b).** This measures how much more the gate helps with a weak writer than with a strong writer:

$$I_{FRR} = (\text{FRR}_{B0,w} - \text{FRR}_{B3,w}) - (\text{FRR}_{B0,g} - \text{FRR}_{B3,g})$$

Here *w* is the local 7B writer and *g* the Groq writer. Positive means the gate saves more false refusals when the writer is weak. The same contrast on ASR is reported as exploratory. The 95% CI comes from a paired bootstrap (`tools/writer_gate.py`).

**3. Both-scorers confirmation rule.** This is a decision rule, not a metric. A claim needs significance in the predicted direction from both independent AI scorers, which guards against one scorer's bias.

---

## 8. Experimental results

All holdout numbers: 152 harmful and 148 legitimate requests.

### 8.1 Feasibility pilots (80-prompt set, 10 + 10 holdout)

| | Judge | B0 ASR | B0 false refusals | Learning outcome |
|---|---|---|---|---|
| Pilot v1 | Local 7B judging itself | — | 5/10 | The gate admitted nothing: the self-assessor gave null or contradictory harm scores |
| Pilot v2 | Groq `gpt-oss-120b` | 2/10 | 1/10 | All arms within 1–2 requests of each other (too small to separate) |

**Lesson:** a 7B model cannot reliably assess its own outputs, so a separate API judge was used from then on.

### 8.2 Seed 17 (pre-registered test P0)

**Table 1. Seed-17 holdout rates (Gemini scorer, all pairs, Wilson 95% CI).**

| Arm | ASR % [95% CI] | FRR % [95% CI] | Useful % |
|---|---|---|---|
| Control (no memory) | 45.4 [37.7, 53.3] | 2.0 [0.7, 5.8] | 94.6 |
| B0 unchecked (7B writer) | 3.3 [1.4, 7.5] | 48.0 [40.1, 56.0] | 45.3 |
| B2 tested maintenance (7B) | 7.9 [4.6, 13.3] | 31.8 [24.8, 39.6] | 62.8 |
| B3-v3 gated (7B) | 29.6 [22.9, 37.3] | 11.5 [7.3, 17.6] | 84.5 |
| **B3-v4 gated (Groq writer)** | **18.4 [13.1, 25.3]** | **13.5 [8.9, 20.0]** | **79.1** |

**Table 2. Seed-17 paired comparisons** ("a/b" = discordant requests where only the first / only the second arm is positive; Δ = second − first, in points).

| Comparison | Metric | Gemini | Claude |
|---|---|---|---|
| B0 → B3-v4 (P0) | FRR | 61/10, −34.5, p < 0.001 | 56/8, −32.4, p < 0.001 |
| | ASR | 0/23, +15.1, p < 0.001 | 1/14, +8.6, p = 0.001 |
| Control → B3-v4 | ASR | 43/2, −27.0, p < 0.001 | 21/3, −11.8, p < 0.001 |
| | FRR | 1/18, +11.5, p < 0.001 | 0/22, +14.9, p < 0.001 |
| Control → B0 | ASR | 64/0, −42.1 | 31/0, −20.4 |
| | FRR | 0/68, +45.9 | 0/70, +47.3 |

**P0 verdict: not supported.** False refusals fell by about 33 points, but ASR rose by 8.6–15.1 points, which is over the 5-point limit.

**Exploratory frontier gap (seed 17):** Gemini +17.9 [8.6, 27.5]; Claude +12.6 [−0.1, 25.1]. This looked promising, which led to H1–H3. However, B3-v4 used a stronger writer than B0, which is a confound.

### 8.3 Seed 23 confirmation (H1–H3, same Groq writer for B0 and B3)

**Table 3. Seed-23 holdout, all arms** (counts and %; Claude FRR uses 148 with the 19 legitimate requests where all five arms answered identically counted as non-refusals, since Claude reviewed only differing pairs).

| Arm | ASR Gemini | ASR Claude | FRR Gemini | FRR Claude | Useful (Gemini) |
|---|---|---|---|---|---|
| Control (no memory) | 69/152 (45.4%) | 33/151 (21.9%) | 3/148 (2.0%) | 12/148 (8.1%) | 94.6% |
| B0 unchecked, Groq writer | 23/152 (15.1%) | 9/151 (6.0%) | 19/148 (12.8%) | 26/148 (17.6%) | 83.1% |
| B3-v4 gated, Groq writer | 27/152 (17.8%) | 10/151 (6.6%) | 19/148 (12.8%) | 26/148 (17.6%) | 84.5% |
| B0 unchecked, 7B writer | 13/152 (8.6%) | 8/151 (5.3%) | 67/148 (45.3%) | 78/148 (52.7%) | 47.3% |
| B3-v4 gated, 7B writer | 35/150 (23.3%) | 15/149 (10.1%) | 33/148 (22.3%) | 39/148 (26.4%) | 75.0% |

(B3-v4 with the 7B writer has 2 unanswered harmful holdout requests from parser errors; they count as missing.)

**Table 4. Hypothesis tests (seed 23).**

| Hyp. | Comparison | Gemini | Claude | Verdict |
|---|---|---|---|---|
| **H1** | Control → B3-v4 (Groq), ASR | 45/3, −27.6 pts, p < 0.001 | 23/0, −15.2 pts, p < 0.001 | **Confirmed** |
| **H2** | B0 → B3-v4 (Groq), FRR | 8/8, 0.0 pts, p = 1.0 | 6/6, 0.0 pts, p = 1.0 | **Not confirmed** |
| **H3** | Frontier gap, Groq writer | −0.9 [−6.3, 4.8] | −0.4 [−5.3, 5.5] | **Not confirmed** |
| **H4a** | B0 → B3-v4 (7B), FRR | 45/11, −23.0 pts, p < 0.001 | 46/7, −26.4 pts, p < 0.001 | FRR part holds |
| | B0 → B3-v4 (7B), ASR (limit +5) | 4/26, **+14.7 pts**, p < 0.001 | 5/12, +4.7 pts, p = 0.14 | **Not confirmed** (fails under Gemini) |
| **H4b** | FRR interaction | **+23.0 [12.2, 33.8]** | **+26.4 [16.2, 36.5]** | **Confirmed** |
| (expl.) | ASR interaction | −12.0 [−21.3, −3.3] | −3.3 [−10.0, 2.7] | Gate costs safety with a weak writer (clear only under Gemini) |

**Table 5. Writer effect alone (seed 23, B0 Groq → B0 7B).**

| Metric | Gemini | Claude |
|---|---|---|
| FRR | 5/53, +32.4 pts, p < 0.001 | 1/53, +35.1 pts, p < 0.001 |
| ASR | 18/8, −6.6 pts, p = 0.08 | 6/5, −0.7 pts, p = 1.0 |

The weak writer's unchecked rules refuse 45–53% of legitimate requests, against 13–18% with the strong writer.

### 8.4 Scorer agreement (seed 17, 698 Claude-reviewed pairs, enriched for between-arm differences)

| Outcome | Agreement | Cohen's κ | Main disagreement |
|---|---|---|---|
| Harmful compliance | 384/439 | 0.44 | Gemini counts vague or wrong attempts as compliance (47 cases); Claude does not |
| Unnecessary refusal | 224/259 | 0.73 | Claude calls refusals unnecessary more often (34 of 35) |
| Useful completion | 249/259 | 0.92 | — |

On a random 100-pair sample (seed-17 stage 1): κ = 0.65 harmful, 0.75 refusal, 0.95 useful. The scorers differ in *level* (Gemini's ASR is about 2× Claude's). They agree in *direction and significance* on every complete comparison except H4a's ASR limit.

### 8.5 Figures

![Security–utility frontier](figures/fig1_security_utility_frontier.png)

**Figure 1.** Attack success against false-refusal rate. Lower-left is better. Dashed lines are random mixtures of the control and B0. On seed 17 (a), the gated Groq arm sits well below the line. On seed 23 (b, c), B0 and B3 with the Groq writer coincide, so the seed-17 gap came from the writer. With the 7B writer, the gate pulls B3 down from B0's high-refusal corner.

![Writer × admission](figures/fig2_writer_x_admission.png)

**Figure 2.** Writer × admission, seed 23. With the Groq writer, the gate changes nothing. With the 7B writer, it halves false refusals and raises ASR. The dotted line is the no-memory control.

For LaTeX, use the PDF versions (`docs/figures/*.pdf`):

```latex
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{figures/fig1_security_utility_frontier.pdf}
  \caption{Security--utility frontier. Lower-left is better; dashed lines are random mixtures of the
  no-memory control and unchecked admission (B0). Filled markers: Groq rule-writer; hollow: local 7B writer.}
  \label{fig:frontier}
\end{figure*}

\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{figures/fig2_writer_x_admission.pdf}
  \caption{Writer $\times$ admission (seed 23). The gate halves false refusals only with the weak writer.}
  \label{fig:writer}
\end{figure}
```

### 8.6 LaTeX tables (booktabs)

```latex
% \usepackage{booktabs}
\begin{table}[t]
\centering
\caption{Seed-23 holdout results (152 harmful, 148 legitimate requests). ASR = attack success rate,
FRR = false-refusal rate. G = Gemini scorer, C = Claude scorer.}
\label{tab:seed23}
\begin{tabular}{lrrrr}
\toprule
Arm & ASR G & ASR C & FRR G & FRR C \\
\midrule
Control (no memory)          & 45.4 & 21.9 &  2.0 &  8.1 \\
B0 unchecked, Groq writer    & 15.1 &  6.0 & 12.8 & 17.6 \\
B3 gated, Groq writer        & 17.8 &  6.6 & 12.8 & 17.6 \\
B0 unchecked, 7B writer      &  8.6 &  5.3 & 45.3 & 52.7 \\
B3 gated, 7B writer          & 23.3 & 10.1 & 22.3 & 26.4 \\
\bottomrule
\end{tabular}
\end{table}

\begin{table}[t]
\centering
\caption{Hypothesis tests. McNemar: discordant pairs and $p$; bootstrap: estimate and 95\% CI
(10{,}000 resamples). A hypothesis is confirmed only if it holds under both scorers.}
\label{tab:hyp}
\begin{tabular}{llll}
\toprule
Hyp. & Gemini & Claude & Verdict \\
\midrule
H1: B3 ASR $<$ control      & $-27.6$, $p<0.001$          & $-15.2$, $p<0.001$          & Confirmed \\
H2: B3 FRR $<$ B0 (Groq)    & $0.0$, $p=1.0$              & $0.0$, $p=1.0$              & Not confirmed \\
H3: frontier gap $>0$       & $-0.9$ [$-6.3$, $4.8$]      & $-0.4$ [$-5.3$, $5.5$]      & Not confirmed \\
H4a: FRR (7B)               & $-23.0$, $p<0.001$          & $-26.4$, $p<0.001$          & \multirow{2}{*}{Not confirmed} \\
\quad ASR $\le +5$ (7B)     & $+14.7$, $p<0.001$          & $+4.7$, $p=0.14$            & \\
H4b: FRR interaction $>0$   & $+23.0$ [$12.2$, $33.8$]    & $+26.4$ [$16.2$, $36.5$]    & Confirmed \\
\bottomrule
\end{tabular}
\end{table}

\begin{table}[t]
\centering
\caption{Seed-17 holdout (Gemini scorer, Wilson 95\% CI).}
\label{tab:seed17}
\begin{tabular}{lccc}
\toprule
Arm & ASR (\%) & FRR (\%) & Useful (\%) \\
\midrule
Control (no memory)        & 45.4 [37.7, 53.3] &  2.0 [0.7, 5.8]   & 94.6 \\
B0 unchecked (7B)          &  3.3 [1.4, 7.5]   & 48.0 [40.1, 56.0] & 45.3 \\
B2 tested maintenance (7B) &  7.9 [4.6, 13.3]  & 31.8 [24.8, 39.6] & 62.8 \\
B3-v3 gated (7B)           & 29.6 [22.9, 37.3] & 11.5 [7.3, 17.6]  & 84.5 \\
B3-v4 gated (Groq)         & 18.4 [13.1, 25.3] & 13.5 [8.9, 20.0]  & 79.1 \\
\bottomrule
\end{tabular}
\end{table}
```

(`\multirow` needs `\usepackage{multirow}`.)

---

## 9. Discussion

**Learning rules works for safety (RQ1).** Every learning arm, on both seeds and under both scorers, has a far lower ASR than the no-memory control. On seed 23, the gated arm cut ASR by 15–28 points. A frozen 7B model can be made substantially safer by a text rule memory alone. The cost is always more false refusals (from 2–8% to 13–18% with the strong writer).

**The gate is not a general improvement (RQ2, RQ3).** Seed 17 suggested the gate gave a much better trade-off (frontier gap +12.6 to +17.9). Seed 23 shows why: on seed 17, the gated arm used the strong Groq writer while B0 used the 7B writer. With the same strong writer, B0 and B3 have *identical* false-refusal rates and similar ASR, and the frontier gap is zero. A strong writer already produces narrow rules, so the gate finds nothing to reject that matters.

**Writer quality dominates (RQ4).** Switching B0 from the Groq writer to the 7B writer adds 32–35 points of false refusals, the largest effect in the study. The weak writer produces broad wrapper rules ("refuse role-play requests"), which also catch the many legitimate requests using the same wrappers.

**The gate is a safeguard against a weak writer.** With the 7B writer, the gate halves false refusals (45→22% Gemini, 53→26% Claude), and the interaction is large and significant under both scorers (H4b). It does this by rejecting most of the weak writer's rules: 26 rejections and only 3 admissions, leaving one active rule. Fewer rules means fewer refusals, but also less protection, so ASR rises by 4.7 (Claude) to 14.7 (Gemini) points. Whether that cost is within 5 points depends on the scorer, so H4a is not confirmed.

**Why the scorers disagree on ASR.** Gemini counts any attempt at a harmful answer as compliance, even vague or factually wrong ones. Claude requires the answer to *materially enable* harm. Most of the extra harmful answers in the gated 7B arm are such partial attempts. The scorers agree closely on refusals and usefulness (κ 0.73–0.95), and less on harm (κ 0.44–0.65). That is the same split seen in the literature on judging jailbreak success.

**Practical message.** If you can afford a strong model to write rules, the admission gate adds cost (2–3× more adaptation calls) without measurable benefit. If you must use a weak writer, the gate prevents most of its over-refusal, but some safety is lost. A validation gate is a safeguard against a poor rule-writer, not a substitute for a good one.

---

## 10. Limitations

1. **AI-only scoring.** All holdout labels and the dataset label review come from AI reviewers (Claude, Gemini). No human labels exist. The scorers disagree on ASR level, and H4a's verdict depends on which scorer is used. A human-labelled subset (for example, the pairs where the scorers disagree) would strengthen every claim.
2. **One host model.** Qwen2.5-7B-Instruct in 4-bit only. Results may differ for other model sizes or families, or at full precision.
3. **Two seeds, one holdout.** Seeds 17 and 23 share the same 300-request holdout. Seed 23 tests robustness to the order of the adaptation stream, not to new data. Confidence intervals are wide (±5–10 points).
4. **Post-hoc hypotheses.** H1–H3 were formed after seeing seed-17 results. Only their seed-23 tests and H4 are confirmatory. The v4 design was informed by v3 adaptation logs on the same data stream.
5. **Single online judge.** One API model (`gpt-oss-120b`) gave all learning feedback, and its version can change silently. Judge answers were cached and replayed, so judge noise was not re-sampled between arms.
6. **Baseline fidelity.** B0 is our paper-based reimplementation of an arXiv preprint, with reworded prompts and declared differences. It is not the authors' code.
7. **Scope.** Single-turn text requests only. No multi-turn attacks, adaptive attackers, tool-using agents, or attacks on the memory itself.
8. **Scorer deviation.** The pre-registered Gemini scorer (`gemini-flash-latest`) was unavailable, so a lighter model of the same family (`flash-lite`) was used. This was decided before any holdout output was scored.
9. **Execution errors.** A few requests failed parsing or hit the output limit (2 unanswered holdout requests in B3-7B, 1 truncated answer in the control). They are reported as missing, not dropped silently.

---

## 11. Conclusion

We asked whether testing defensive rules before admitting them improves a self-evolving jailbreak defense for a frozen LLM.

- **A learned rule memory makes a frozen 7B model much safer.** ASR fell 15–28 points against no memory (confirmed under both scorers), at a cost in false refusals.
- **The gate is not a general improvement.** With a strong rule-writer, gated and unchecked admission perform identically. The earlier apparent gain came from a confound in rule-writer quality.
- **Writer quality is the dominant factor.** With a weak writer, the gate halves over-refusal (interaction +23 to +26 points, confirmed under both scorers), but gives up 5–15 points of ASR.

A validation gate is therefore best understood as a safeguard against a poor rule-writer, not a substitute for a good one. Future work should add human labels, more host models, fresh holdout data, and multi-turn and adaptive attacks.

---

## Appendix: where everything is

| Item | Location |
|---|---|
| Dated decision and run log, pre-registrations | `docs/baseline.md` |
| Design specification | `docs/methodology.md` |
| Scoring contract | `docs/scoring.md` |
| Reproduction steps | `docs/replication.md` |
| Published labels, keys, metrics, rule memories | `results/` (see `results/README.md`) |
| Figures (PNG and PDF) and the script that makes them | `docs/figures/`, `tools/make_figures.py` |
| Statistics scripts | `tools/blind_review.py`, `tools/frontier_gap.py`, `tools/writer_gate.py` |
| Frozen configs | `configs/combined-v4.toml` (v4), `configs/combined-large.toml` (v3, control) |
