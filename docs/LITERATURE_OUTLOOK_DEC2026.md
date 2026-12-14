# May–December 2026 Literature Outlook: Adaptive RAG, Internal Probes & Length Control

> **Snapshot Date:** December 14, 2026  
> **Scope:** Distilled from a three-track OpenAlex + arXiv sweep (verified titles, venues, DOIs, and full-text tables across 176 unique papers / 186 cataloged entries spanning adaptive/agentic RAG, mechanistic interpretability & retrieval harm, and length/horizon confounding).

Between the original May 2026 experiments in this repository and December 2026, dynamic-RAG triggering shifted away from mid-generation token/entropy heuristics and $K$-sample consistency forks toward three concrete directions: **(1) zero-decode (`< 1 ms`) prefill and post-retrieval probes**, **(2) RL-trained multi-turn search policies with segment/budget credit assignment**, and **(3) counterfactual utility and length-matched evaluation**.

---

## 1. The Pre-Retrieval Information Wall & Counterfactual Retrieval Harm

Earlier trigger work implicitly treated *retrieval* as harmless insurance whenever a model looked uncertain. Late-2026 counterfactual audits broke that assumption:

- **Retrieval actively hurts on clean/wrong-context queries (`1.5–8.8%` harm):** Qian et al., *When Should Active RAG Retrieve? A Budget-Aware Evaluation of Utility, Calibration, and Cost* (KDD 2026 Workshop, [`arXiv:2607.24010`](https://arxiv.org/abs/2607.24010)) evaluate uncertainty, BM25, and complexity routers against paired counterfactual utility. Even standard BM25 retrieval hurts **8.8%** on 2WikiMultiHopQA, **4.0%** on HotpotQA, and **1.5%** on MuSiQue (`52/60` harms come from distractor and comparison errors), while thresholded uncertainty gates overshoot nominal `50%` retrieval budgets in **40–100%** of future test splits (`28.6–65.7%` under split transfer).
- **The Coverage Illusion (`72.2%` vs. `<= 26.2%`):** *The Coverage Illusion* (GroundLM 2026, [`arXiv:2605.27220`](https://arxiv.org/abs/2605.27220)) finds that synthetic verbose benchmarks imply `>90%` of queries need LLM rewriting, whereas real production keyword traffic needs it on `27.8%`. Across real traffic, four pre-retrieval ML router families achieve `<= 26.2%` augmentation-free accuracy, whereas a zero-training $O(1)$ post-retrieval cascade (`has_sources`) reaches **72.2%** and cuts latency by **-31.8%**.
- **Marginal search gain is nearly orthogonal to historical uncertainty:** `SearchHorizonBench` ([`arXiv:2610.34714`](https://arxiv.org/abs/2610.34714), `45,632` paired counterfactual continuations across `3,168` questions) shows the marginal gain of issuing another search varies with `SD = 21.4 pp`, while tested historical trajectory signals explain **`< 2%`** of that variance.
- **Confidence collapses where RAG helps most:** She et al., *When Confidence Fails* ([`arXiv:2611.33210`](https://arxiv.org/abs/2611.33210)) test five uncertainty estimators (first-token probability, margin, entropy, self-consistency, verbalized confidence) on biomedical QA: AUROC is `0.78–0.89` on easy exams (where RAG helps `+2.4%` to `-1.4%`), but collapses to **`0.506`** on hard specialist questions where RAG adds **`+11.2%`** (and five post-hoc calibrators peak at `0.507`).
- **Why RLHF and post-training flatten token probabilities:** `TASR` (KDD 2026 Workshop, [`arXiv:2606.13814`](https://arxiv.org/abs/2606.13814)) documents verbalized `1–5` confidence collapsing under RLHF (`96.5%` of outputs equal `5`), and `TARG` (TMLR 2026, [`arXiv:2511.09803`](https://arxiv.org/abs/2511.09803)) shows fixed token-entropy/margin thresholds drop `-5.4` to `-15.4` EM under dataset shift (e.g., `83.6% -> 68.2%` `NQ -> TriviaQA`) while naive mid-decode re-checking blows per-query latency from `4.1s` to `20.6s`.

---

## 2. Production Serving & The Rise of `0`-Decode (`< 1 ms`) Probes

Modern serving stacks (`vLLM` automatic prefix caching, `SGLang` RadixAttention, and program-aware KV schedulers like `ThunderAgent`, [`arXiv:2602.13692`](https://arxiv.org/abs/2602.13692)) optimize uninterrupted decode-to-EOS and KV prefix reuse. Mid-sentence pauses with $K=5$ or $K=20$ branch forks (`SeaKR` averaging `9.4–14.3` LLM calls/query) conflict directly with KV-cache efficiency, and black-box/gateway deployments ([`Boateng et al., 2026`](https://arxiv.org/abs/2606.18947), EMNLP 2026 Industry) decouple search completely from token logits.

When weights *are* white-box, 2026 work largely replaced $K$-sample mid-decode triggers with two cheaper mechanisms:

### 2.1 Zero-Decode Prefill & Post-Retrieval Probes
| Method | Venue / ID | Mechanism | Key Verified Finding |
| :--- | :--- | :--- | :--- |
| **Probe&Prefill** (`When2Tool`) | [`arXiv:2605.09252`](https://arxiv.org/abs/2605.09252) | All-layer prefill linear probe (`0` decode tokens) | **0.89–0.96 AUROC** (`When2Tool`), cuts `Search-o1` calls `-50% to -56%` in **`0.35–0.69 ms`**. |
| **Ignorance Is Shared** | COLM 2026 Wkshp ([`arXiv:2611.41565`](https://arxiv.org/abs/2611.41565)) | `0`-decode Ridge & MLP probe across `791K` facts | **0.890–0.953 AUROC** separating known vs. `0/8` unknown facts; avoids `>= 98.8%` wasted CoT tokens. |
| **Adaptive-TIR** | [`arXiv:2612.18312`](https://arxiv.org/abs/2612.18312) | Last-input linear probe + 3-band cascade (`<= 80` draft tok) | **0.821 AUROC** on NQ; cuts tool dispatch `19.5–95.4%` and harmful tool flips `16.6% -> 6.6%`. |
| **LLM Microscope** | [`arXiv:2510.04013`](https://arxiv.org/abs/2510.04013) | 1st-output-token RF probe + Logit Lens `ECS+PKS` | **0.747–0.847** TriviaQA AUC; internal `Delta Psi` catches wrong context on **79.2%** vs `21.4%` prompting. |
| **Knowing Before Answering** | COLM 2026 ([`arXiv:2608.27661`](https://arxiv.org/abs/2608.27661)) | `0`-decode post-retrieval 3-way probe (`Answer/Refuse/Conflict`) | **0.69–0.91 Acc** across 16 models (`0.84–0.92` zero-shot on RAGTruth vs `Self-RAG 0.340`). |
| **RINSE** | [`arXiv:2609.37469`](https://arxiv.org/abs/2609.37469) | `0`-decode cross-passage evidence sufficiency (`1.5B` reader) | **0.837** pairwise multi-hop accuracy in **36.5 ms/query** (`HotpotQA/2Wiki/MuSiQue`). |
| **No Answer Needed** | ICLR 2026 Wkshp ([`arXiv:2509.10625`](https://arxiv.org/abs/2509.10625)) | Question-only Diff-in-Means prefill linear probe | **0.734–0.804 AUROC** on TriviaQA, yet **collapses on GSM8K (`0.499–0.579`)** — separating factual recall from reasoning difficulty. |

### 2.2 Single-Pass Training-Free Attention & Corpus Alternatives
- **RAUQ** (ICML 2026, [`arXiv:2505.20045`](https://arxiv.org/abs/2505.20045)): Combines token probabilities with recurrent Uncertainty-Aware Heads at `< 1%` extra compute. Beats supervised probes dramatically under 10-task leave-one-dataset-out OOD transfer (`0.432` PRR vs. `LookbackLens 0.166`, `SAPLMA 0.027`).
- **SinkProbe** (ICML 2026, [`arXiv:2604.10697`](https://arxiv.org/abs/2604.10697)) & **DarkLens** ([`arXiv:2610.23182`](https://arxiv.org/abs/2610.23182)): Show hallucinations correspond to collapse toward high-value-norm **attention sinks** (`0.758–0.896 ROC-AUC`, mathematically subsuming `LapEigvals`) and reduced **unembedding dark-space** norm.
- **QuCo-RAG** (ACL 2026 Findings, [`arXiv:2512.19134`](https://arxiv.org/abs/2512.19134)): Replaces internal uncertainty with pre-training corpus entity frequency & co-occurrence over 4T tokens via Infini-gram (`+5.3 to +12.0 EM` over `SeaKR`/`DRAGIN`/`ETC` on `OLMo-2`, `1.84–2.50` LLM calls vs. `SeaKR` `9.4–14.3`).
- **Mechanistic Limits Still Open:** *Length Is Cheap, Competition Is Not* ([`arXiv:2611.04169`](https://arxiv.org/abs/2611.04169), `126,473` trials) shows retrieval context rot stems from rival-key attention competition (`R^2 = 0.35–0.58` for `log(1/a*)` vs. `<= 0.08` for length); *The Attribution Blind Spot* ([`arXiv:2610.09493`](https://arxiv.org/abs/2610.09493)) proves high-AUC diagnostic vectors (`Delta h` L2 norm, `0.978` AUC) yield `0/110` causal source flips; and *Recall vs. Truthfulness* (ACL 2026 Findings, [`arXiv:2510.09033`](https://arxiv.org/abs/2510.09033)) shows hidden states track parametric recall (`0.91–0.93` on unassociated hallucinations) rather than truth (`0.58–0.69` on spurious-association errors).

---

## 3. Formalizing Length & Horizon Confounding (and Why Pooled OLS Fails)

An exhaustive OpenAlex forward-citation census of all **156 unique papers** citing seven foundational length-confound and commitment works (`Santilli 2025`, `Vashurin 2025`, `Janiak 2025`, `Ielanskyi 2025`, `Zhang 2024/2025`, `Wang 2026`, `Datta 2026`) turned up **0 / 156** papers applying length control to RAG or tool-call triggering.

At the same time, late-2025/2026 methodology superseded naive pooled OLS (`s ~ log(tokens + 1)`):

1. **Within-Problem $1/f^{0.75}$ Drift Breaks `.min`/`.max` Trajectory Scores:** Mallappa ([`arXiv:2610.36709`](https://arxiv.org/abs/2610.36709)) proves token confidence follows a slow-drifting $1/f^{0.75}$ spectrum, making windowed-minimum confidence (`DeepConf`) mechanically lower on longer chains (`r_s = -0.53` MATH500, `-0.75` GSM8K). Within-problem log-length residualization drops `DeepConf` from `0.625` to chance (`0.486` MATH500; `0.520` GSM8K).
2. **Realized Horizon Leakage in Agents:** Lin et al. ([`arXiv:2609.07395`](https://arxiv.org/abs/2609.07395), citing Santilli 2025) show realized trajectory length $T$ leaks ReAct outcomes (`0.771` success at 3 steps vs. `0.133` at 6 steps on HotpotQA) and checkpoint bootstrap understates CI width by `~2x`; they introduce `TC-ECE`, a causal `(t, t/B)` horizon baseline, and trajectory-clustered nested bootstrap.
3. **Quality-Preserving & Nonparametric Controls:** Vashurin et al. (*UNCERTAINTY-LINE*, EMNLP 2025, [`arXiv:2505.19060`](https://arxiv.org/abs/2505.19060)) distinguish unlabeled residualization (which strips valid quality-length signal when $q(y)$ correlates with length) from two-stage residualization; Wang et al. (*ASLEC-CASL*, ACL 2026 Findings, [`arXiv:2604.06834`](https://arxiv.org/abs/2604.06834)) isolate step-initial dilution; Braun et al. (*U-Space*, [`arXiv:2610.09087`](https://arxiv.org/abs/2610.09087)) establish **10-quantile length-matched within-bin evaluation** alongside single-pass `U-LENS` projections (`71.1% -> 69.3%` length-matched vs. `Generation length` `68.6% -> 52.4%`).
4. **Judge Marginalization & Tail-Spike Debiasing:** Ielanskyi et al. (*SP-MoJI*, ICLR 2026, [`arXiv:2510.02279`](https://arxiv.org/abs/2510.02279)) average across `>= 4` judges to suppress single-judge variance, and Chen & Li (*Tail-CRC*, [`arXiv:2611.31065`](https://arxiv.org/abs/2611.31065)) replace sum/max NLL with upper-$k$ CVaR over answer spans.
5. **Early Commitment Without `</think>`:** Datta et al. (*LLMs Decide Early and Explain Later*, Findings EMNLP 2026, [`arXiv:2604.22266`](https://arxiv.org/abs/2604.22266)) demonstrate that `96.4–99.0%` of tool selections and `53.5–68.5%` of search queries lock in at step 0 while wasting `41–65%` of reasoning tokens afterward, pairing linear probes with a causal `hold-for-k` persistence filter.

---

## 4. Migration to RL-Trained Agentic Search & Over-Searching Control

Rather than bolting training-free triggers onto frozen decodes, mainstream adaptive RAG moved into end-to-end multi-turn RL policies — while running straight into over-searching, abstention loss, and evidence-bypassing:

- **Base Paradigm (`Search-R1`, COLM 2025, [`arXiv:2503.09516`](https://arxiv.org/abs/2503.09516)):** Outcome-trained PPO/GRPO search agents (`37.3–38.5 EM` 7-task average on `Qwen2.5-7B-Instruct` with `E5-base-v2 + Wiki-18`), yet prone to always-search degeneracy (`0.1` Search-Decision `F1_dec` in `AdaSearch`) and GRPO collapse ([`arXiv:2512.04220`](https://arxiv.org/abs/2512.04220)).
- **Step / Segment Credit & Budget Discipline:**
  - `Over-Searching in Search-Augmented LLMs` (EACL 2026, [`arXiv:2601.05503`](https://arxiv.org/abs/2601.05503)): Introduces `OverSearchQA` (`1,188` matched pairs), **Dual Accuracy**, and **Tokens Per Correctness (`TPC`)**, showing search degrades unanswerable abstention (`54.7% -> 47.7%`) and doubles `TPC` (`381.9 -> 765.0`).
  - `CARL` (NeurIPS 2026 Spotlight, [`arXiv:2605.27788`](https://arxiv.org/abs/2605.27788)): SMDP TD(0) segment critic improves 3-task BM25 EM from `35.9` (`Search-R1`) to `42.5` while cutting expensive Tier-2 tool rates `82.6% -> 38.6%`.
  - `PiCA` (NeurIPS 2026, [`arXiv:2605.09287`](https://arxiv.org/abs/2605.09287)): Pivot-based potential shaping hits `42.6 EM / 51.2 F1` on the `Search-R1` 7-QA suite.
  - `AdaSearch` (EMNLP 2026, [`arXiv:2512.16883`](https://arxiv.org/abs/2512.16883)): Two-stage RL lifts `F1_dec` from `0.1` (`Search-R1`) to `54.0` while cutting search calls `-34%` and latency `-20%`.
  - `ParetoPush` ([`arXiv:2612.14034`](https://arxiv.org/abs/2612.14034)): Prefix-probed stopping distillation finds `21–29%` of RL search trajectories pass a superior earlier stop and `3–7%` search themselves out of an already-correct answer, reaching `52.93` judge accuracy at `1.98` calls (`1.60` Pareto hypervolume).
  - `EchoSpec` ([`arXiv:2611.20034`](https://arxiv.org/abs/2611.20034)): Exposes the flip side — 8 paraphrased false echoes cause 7 RL search agents to **halt prematurely** and overturn `58–73%` of clean-correct answers unless trained for world-invariant primary-evidence reach.
  - `GCA` ([`arXiv:2610.23148`](https://arxiv.org/abs/2610.23148)): Shows `Search-R1`'s grounded evidence share drops from `84.0% -> 42.9%` on `Bamboogle`, recovering `93.4–94.1%` grounded share via sub-outcome token routing.
- **Harder De-Contaminated Benchmarks:** Static 10-paragraph pools and single-turn `Wiki-18` runs gave way to `BrowseComp-Plus` (ACL 2026, [`arXiv:2508.06600`](https://arxiv.org/abs/2508.06600), where `Search-R1` hits only `3.86%`) and `SealQA` (ICLR 2026, [`arXiv:2506.01062`](https://arxiv.org/abs/2506.01062), where turning search *on* drops `DeepSeek-R1-671B` from `22.4% -> 11.0%`).

---

## 5. Design Checklist for Future Counterfactual Trigger Studies

Anyone revisiting length-controlled retrieval or tool-call triggering should treat these five rules as table stakes:

1. **Separate knowledge gaps from distractor tolerance:** Keep the no-retrieval arm strictly question-only, run a real retriever (`BM25` / dense `E5`) as the primary treatment arm, and keep gold-only context as an upper bound.
2. **Analyze within cell and within length strata:** Never pool heterogeneous models or datasets into an unstratified raw length baseline; report per-cell nested logistic comparisons and 10-quantile length-matched AUROC/AUPRC (`U-Space`, `Lin 2026`).
3. **Price the trigger and the harm:** Report `AUROC(lift = +1 | closed wrong)`, counterfactual harm rates (`lift = -1`), and end-to-end wall-clock + raw-token Pareto curves against `0`-decode probes and an `always-retrieve` baseline.
4. **Match inference kernels and stop tokens across arms:** Pin identical attention kernels (`sdpa`/`eager`), decode with all model turn-end delimiters (`<turn|>`), and use multi-judge/exact-span grading (`SP-MoJI`) rather than brittle punctuation splitters.
5. **Pre-register candidate grids and ship full paired traces:** Hold out a dev slice for exploratory feature engineering, enforce Holm/Bonferroni over the *entire* explored hypothesis space, and publish all paired JSONLs with SHA-256 manifests.
