# Length Is the Floor (May 2026 Study + December 2026 Post-Mortem)

> **Archival Notice (December 2026)**  
> **Original study executed in May 2026** ([paper](paper/main-render.pdf), [live interactive explainer](https://tigboatnc.github.io/RAG-Triggers-are-Length-Confounded/), [source](website/index.html)).  
> **Archival Post-Mortem & Literature Outlook conducted in December 2026 using frontier LLMs**, combining a first-principles audit of the manuscript, decoding pipeline, math, logs, and judge cache with a 176-paper OpenAlex + arXiv sweep covering May–December 2026.
>
> **Bottom line:** The published numbers match the experiment logs faithfully, and a narrow within-model signal survives length control on Qwen2.5-7B. However, the headline thesis (*"four length-residualized triggers from three families predict retrieval helpfulness, led by FCT"*) does **not** hold as stated—due to a distractor-filtering prompt inversion, cross-architecture Simpson's-paradox pooling, an undisclosed post-hoc model drop, a non-online `9.4×–22.0×` flagship metric, and subtle LLM harness bugs (`bf16` attention kernel mismatch, missing `<turn|>` stop tokens, and regex boundary splits). The code, paper, and interactive explorer are preserved cleanly here so practitioners can learn directly from those failure modes and see how the field moved on by late 2026.

---

## 1. What the May 2026 Study Asked & What Is in This Repo

The original project audited **16 training-free dynamic-RAG retrieval triggers across 7 signal families** (`Qwen2.5-7B-Instruct` and `Gemma-4-26B-A4B-it` on `HotpotQA` and `2WikiMultiHopQA`, $n = 800$ paired traces). Building on length-confounding critiques of LLM uncertainty estimation ([Santilli et al., ACL 2025](https://arxiv.org/abs/2504.13677); [Vashurin et al., EMNLP 2025](https://arxiv.org/abs/2505.19060)), it asked two questions:

1. After removing response length via OLS residualization (`s_resid = s - alpha - beta * log(tokens + 1)`), do training-free dynamic-RAG triggers still predict whether external evidence flips a wrong answer to a right one (`lift_em = +1`)?
2. Does a proposed answer-stabilization metric, **First-Commitment Time (`FCT`)**, capture pre-commitment uncertainty better than entropy, attention (`DRAGIN-RIND`), or consistency baselines?

### Cleaned Repository Map

| Path | Contents |
| :--- | :--- |
| [`paper/`](paper/) | May 2026 manuscript source ([`main.tex`](paper/main.tex)), compiled PDF ([`main-render.pdf`](paper/main-render.pdf)), and repaired BibTeX ([`custom.bib`](paper/custom.bib)) |
| [`website/`](website/) | Interactive 7-tab May 2026 explainer ([`index.html`](website/index.html)) covering models, triggers, datasets, hypotheses, evaluation, and LLM-as-Judge |
| [`scripts/`](scripts/) | GPU decode, dataset builder, & signal-capture pipeline (`04f_run_qa_sota.py`, `04l_oracle_retrieve_decode.py`, `04_run_qa.py`, `04_dataset.py`, `04_dataset_2wiki.py`, `qa_grading.py`, `sysinfo.py`, `crv/`) |
| [`analysis/`](analysis/) | Statistical audit scripts (`signal_lib.py`, `moonshot_explore.py`, `e7_bonferroni_and_spearman.py`, `uncertainty_line_audit.py`, `llm_judge_audit.py`) and pre-computed `.out` / `.json` logs |
| [`figs/`](figs/) | Headline survivor forest plot ([`survivor_forest.png`](figs/survivor_forest.png), [`survivor_forest.pdf`](figs/survivor_forest.pdf)) |
| [`docs/`](docs/) | [December 2026 Literature Outlook](docs/LITERATURE_OUTLOOK_DEC2026.md) and captured environment lockfile ([`env_lockfile.txt`](docs/env_lockfile.txt)) |

Raw multi-GB trace JSONLs (`runs/`) are excluded from this repository; pre-computed `.out` and `.json` audit outputs live directly in [`analysis/`](analysis/). To browse the interactive explainer, visit **[tigboatnc.github.io/RAG-Triggers-are-Length-Confounded](https://tigboatnc.github.io/RAG-Triggers-are-Length-Confounded/)** or serve [`website/`](website/) locally:

```bash
python3 -m http.server -d website 8000
```

---

## 2. What Failed: The December 2026 First-Principles Audit

A line-by-line review of the May 2026 code, statistical pipeline, execution logs, and `gpt-4o-mini` judge outputs uncovered four structural failures—plus several subtle LLM evaluation traps worth documenting explicitly.

### 2.1 Construct Inversion: "Closed-Book" Was 10-Paragraph Distractor RAG

- In [`scripts/04f_run_qa_sota.py`](scripts/04f_run_qa_sota.py), the baseline "closed-book" arm injected **all 10 candidate paragraphs** (`record["paragraphs"]`: 2–4 gold supporting paragraphs plus 6–8 distractors) directly into the prompt.
- In [`scripts/04l_oracle_retrieve_decode.py`](scripts/04l_oracle_retrieve_decode.py), `_filter_to_supporting` merely deleted the 8 distractors, leaving a strict subset of the baseline prompt.
- Because the gold evidence was already in the baseline prompt, baseline EM sat at **52–58%** across cells. No external retriever (`BM25`, `Contriever`, `E5`, `BGE`) or query formulation was ever run. Consequently, `lift_em = +1` measured **long-context distractor sensitivity** rather than parametric knowledge gaps or real retrieval utility.

### 2.2 Flagship Trigger (`FCT`) Was Retrospective, Cost `9.4×–22.0×` Always-RAG, and Reduced to Datta et al.'s `t*`

- **Not an online trigger:** [`fct_score`](analysis/moonshot_explore.py#L141-L169) requires $a_{\text{final}}$ from the *completed* decode plus $K=5$ sampled 40-token continuations at every sentence boundary (median `16–18 s` per question vs. `1.6–1.9 s` gold-context decode on Qwen, `9.4×–13.6×` mean wall-clock; median `204–230 s` vs. `10.5–11.8 s` on Gemma, `20.7×–22.0×` mean wall-clock). Gemma's master decode hit `123,514s` (`34h 18m`) and aborted at a 30-hour wall-clock cap (contrasting with the `"~15 h"` claimed in the manuscript).
- **Silent trace dropping:** `fct_score` returned `None` whenever fewer than 2 boundaries extracted an answer, dropping **102 / 800 traces** (including **19 / 108 positives** and **35%** of `Qwen × 2Wiki` positives), whereas competing signals imputed `0.0`.
- **Algebraic equivalence:** Over 20,000 simulated non-monotone trajectories, `FCT` equals `(t* + 1) / (n - 1)` from [Datta et al. (2026)](https://arxiv.org/abs/2604.22266) *exact-to-equality* whenever the last-step majority matches $a_{\text{final}}$ (regardless of monotonicity), and falls back to a hardcoded `1.0` flag otherwise.
- **No within-model significance over length:** Inside either architecture alone, FCT did not significantly beat `tokens_generated` (`Qwen Δ = +0.057 [-0.095, +0.209]`; `Gemma Δ = +0.143 [-0.012, +0.296]`).

### 2.3 Cross-Cell Pooling (Simpson's Paradox) & Researcher Degrees of Freedom

| Analysis Pool (same underlying traces) | Raw `tokens` AUROC | `DRAGIN-RIND` Δ | `ent.max` Δ | `min_majority` Δ | `FCT` Δ | Bonferroni Survivors ($k=15$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Phi-4-mini` only | `0.622` | `−0.120` | `−0.171*` | `−0.133` | `−0.283` | `0` |
| `Qwen2.5-7B` only | `0.512` | `+0.094` | `+0.054` | `+0.136*` | `+0.057` | `0` |
| `Gemma-4-26B` only | `0.558` | `+0.091` | `+0.045` | `+0.033` | `+0.143` | `0` |
| `Phi + Qwen` | `0.564` | `+0.001` | `−0.031` | `+0.002` | `+0.015` | `0` |
| `Phi + Qwen + Gemma` (pre-registered) | `0.519` | `+0.079*` | `+0.053` | `+0.057` | `+0.128*` | `0` |
| **`Qwen + Gemma` (paper headline)** | **`0.474`** | `+0.167*` | `+0.137*` | `+0.149*` | `+0.190*` | **`4`** |

- **Why pooling manufactured survivors:** Individual cell raw `tokens_generated` AUROCs were `0.572`, `0.457`, `0.611`, and `0.518`, yet pooling `Qwen + Gemma` pushed the raw baseline down to **`0.474`**—below 3 of the 4 cells—because Qwen wrote roughly half as many tokens as Gemma while carrying a higher positive rate (`65/400` vs. `43/400`). Only `24.8%` of pooled positive–negative pairs came from the same cell.
- **Inflated false-positive rate:** Null simulations matching the paper's pooled protocol gave zero-information signals a `+0.016` to `+0.044` Δ subsidy and a **5.5–18.5%** one-sided false-positive rate at nominal 2.5%.
- **Undisclosed post-hoc pool selection & multiplicity:** `Phi-4-mini-instruct` was run in the pre-registered three-architecture bracket (`0/4` Bonferroni survivors) and dropped after seeing `Phi+Qwen` FCT fail, without mention in the manuscript. Meanwhile [`analysis/e7_bonferroni_and_spearman.py`](analysis/e7_bonferroni_and_spearman.py#L72) hardcoded `N_SIGNALS_FOR_BONFERRONI = 15` while testing 17 signals in that run, and `~102+` candidate×pool×formula combinations were explored on the same traces.
- **Target conflation:** `62.9%` of `lift_em != +1` negatives were already closed-arm correct (`closed_em = 1`). An oracle that flags closed errors with zero retrieval-lift knowledge scores `0.814` AUROC on `lift_em = +1`, meaning raw AUROC mostly measured error detection rather than conditional helpfulness (`AUROC(lift = +1 | closed_em = 0)`).

### 2.4 Subtle LLM Harness Traps Worth Highlighting

Even putting construct validity and pooling aside, the audit surfaced several engineering traps that silently corrupt LLM evaluation pipelines:

1. **Attention kernel mismatch (`eager` vs. `sdpa` in `bf16`):** [`scripts/04f_run_qa_sota.py`](scripts/04f_run_qa_sota.py#L601) loaded `attn_implementation="eager"` (to read attention maps for `DRAGIN`), while [`scripts/04l_oracle_retrieve_decode.py`](scripts/04l_oracle_retrieve_decode.py#L196) defaulted to HuggingFace `sdpa`. On identical 200 Gemma prompts with greedy decoding, switching only `eager` → `sdpa` flipped EM on **29 / 200 (14.5%)** traces symmetrically (`13 vs. 16`, $p = 0.71$)—accounting for roughly **69%** of Gemma's observed `84 / 400` `lift != 0` flips. Net Gemma EM change under gold context was indistinguishable from noise (`+43` helped vs. `−41` hurt, McNemar $p = 0.91$).
2. **Missing model-specific stop tokens (`<turn|>`):** Both decoding loops terminated only on `tokenizer.eos_token_id` and ignored Gemma's `<turn|>` delimiter. As a result, `//thought` or next-turn continuation text leaked onto answers (e.g., `Sky News//thought`, `Canadatogether`), creating **23 / 108** spurious `"helped"` positives—including **15 / 19 (79%)** of `Gemma × HotpotQA` positives and **8 / 24 (33%)** of `Gemma × 2Wiki`.
3. **Regex boundary over-splitting:** [`scripts/qa_grading.py`](scripts/qa_grading.py) split extracted answers on case seams and periods, turning `"McLaren Vale"` into `"Mc"`, `"C. W. Grafton"` into `"C"`, and `"Hero No. 1"` into `"Hero No"` (misgrading **11%** of Gemma HotpotQA oracle answers).
4. **Off-by-one hook order & silent fallback dependencies:** `DRAGIN-RIND` consumed attention from step `gen[k-1]` after `gen[k]` had been registered (confirmed on **751 / 751** 2-token steps yielding `RIND > 0` where true off-diagonal attention must be `0`, i.e., ingesting self-attention $A_{i,i}$). Meanwhile `spacy` and `rank_bm25` were omitted from `environment.yml`, silently shrinking DRAGIN's stopword list from ~326 words to 51 and disabling `u_ent` (35% of `RSUS`); `SELFDOUBT-T1` (`hvr.max`) was identically `0` on all 200 `Qwen × HotpotQA` traces; [`scripts/crv/sota_capture.py`](scripts/crv/sota_capture.py#L588) reseeded a constant (`self.seed`) instead of `self.seed + step_idx` at every boundary; and in the original May 2026 snapshot, the headline `D1`/`D2` closed-book JSONLs were missing from disk (`Qwen D1` was a 0-byte file).

### 2.5 What Held Up

- **Faithful log transcription:** All **234** table cells and 30 of 37 inline claims in the manuscript match the shipped `analysis/*.out` files.
- **Label & judge integrity:** All **800** paired `lift_em` labels and `gpt-4o-mini` judge agreements ($\kappa = 0.707$ across 1,600 API judgements) reproduce exactly.
- **Correct statistical primitives:** Tied-rank AUROC, OLS residuals, and Spearman $\rho$ match `sklearn`/`scipy` to `1e-15`; within-model `SeaKR` uncentered Gram log-det tracks `INSIDE` EigenScore at Spearman `0.995`.
- **Cell-stratified signal vs. chance:** Evaluated within cell (avoiding Simpson's-paradox pooling), cell-stratified residualized AUROC clears `0.50` at Bonferroni ($k=17$) for `DRAGIN-RIND` (`0.614`), `min_majority` (`0.625`), `flip_rate K=5` (`0.620`), and `flip_rate K=1` (`0.604`)—driven primarily by genuine within-model variance on Qwen (`+65` helped vs. `−25` hurt under distractor removal).

---

## 3. How the Domain Moved (May → December 2026 Outlook)

Between May and December 2026, dynamic-RAG and agentic-search research largely abandoned $K$-sample mid-decode white-box triggers. See **[`docs/LITERATURE_OUTLOOK_DEC2026.md`](docs/LITERATURE_OUTLOOK_DEC2026.md)** for the full structured synthesis and curated 2026 reading list. Five developments explain why:

1. **Serving stacks & APIs broke mid-decode branching.** Production inference (`vLLM` Automatic Prefix Caching, `SGLang` RadixAttention, [`ThunderAgent` (2026)](https://arxiv.org/abs/2602.13692)) relies on continuous prefix-cached decoding to EOS rather than per-sentence pauses or $K$-way KV forks (`KVFocus`, [`2611.36349`](https://arxiv.org/abs/2611.36349); `ProphetKV`, [`2602.02579`](https://arxiv.org/abs/2602.02579)), while gateway architectures ([`Boateng et al., EMNLP 2026 Industry`](https://arxiv.org/abs/2606.18947)) and black-box APIs decouple retrieval from token logits.
2. **Pre-retrieval uncertainty hit an information wall.** Counterfactual audits proved retrieval harms **1.5–8.8%** of queries ([`Qian et al., KDD 2026 Wkshp`](https://arxiv.org/abs/2607.24010)) and threshold routers miss target budgets on `40–100%` of held-out splits; [`The Coverage Illusion` (GroundLM 2026)](https://arxiv.org/abs/2605.27220) showed an $O(1)$ post-retrieval `has_sources` check beats all pre-retrieval ML routers (`72.2%` vs. `<= 26.2%`); [`SearchHorizonBench`](https://arxiv.org/abs/2610.34714) found historical trajectory signals explain `< 2%` of marginal next-search gain variance; and [`She et al., When Confidence Fails`](https://arxiv.org/abs/2611.33210) showed confidence collapses to `0.506` AUROC on hard specialist queries where RAG helps `+11.2%`.
3. **Zero-decode (`< 1 ms`) prefill & post-retrieval probes replaced decode sampling.** When weights are accessible, single-pass prefill probes detect factual ignorance before generation starts ([`Probe&Prefill`](https://arxiv.org/abs/2605.09252), `0.35–0.69 ms`; [`Ignorance Is Shared`, COLM 2026 Wkshp](https://arxiv.org/abs/2611.41565); [`Adaptive-TIR`](https://arxiv.org/abs/2612.18312)), while post-retrieval prefill probes triage `Answer / Refuse / Conflict` ([`Knowing Before Answering`, COLM 2026](https://arxiv.org/abs/2608.27661)) and multi-hop evidence sufficiency ([`RINSE`](https://arxiv.org/abs/2609.37469), `36.5 ms`). Training-free single-pass attention metrics ([`RAUQ`, ICML 2026](https://arxiv.org/abs/2505.20045); [`SinkProbe`, ICML 2026](https://arxiv.org/abs/2604.10697)) and corpus co-occurrence checks ([`QuCo-RAG`, ACL 2026 Findings](https://arxiv.org/abs/2512.19134)) superseded multi-rollout uncertainty triggers—while mechanistic audits exposed persistent recognition–compliance gaps ([`Length Is Cheap, Competition Is Not`](https://arxiv.org/abs/2611.04169); [`The Attribution Blind Spot`](https://arxiv.org/abs/2610.09493)).
4. **Length & horizon confounding became formalized.** Following [Santilli et al. (ACL 2025)](https://arxiv.org/abs/2504.13677) and [Vashurin et al. (EMNLP 2025)](https://arxiv.org/abs/2505.19060), late-2026 work proved `.min`/`.max` trajectory aggregators act as mechanical length proxies under $1/f^{0.75}$ drift ([`Mallappa, 2026`](https://arxiv.org/abs/2610.36709)), formalized ReAct horizon leakage and trajectory-clustered bootstrap ([`Lin et al., 2026`](https://arxiv.org/abs/2609.07395)), and moved to 10-quantile length-matched stratification ([`U-Space`](https://arxiv.org/abs/2610.09087)), causal step regression ([`ASLEC-CASL`, ACL 2026 Findings](https://arxiv.org/abs/2604.06834)), and multi-judge marginalization ([`SP-MoJI`, ICLR 2026](https://arxiv.org/abs/2510.02279)). Notably, an exhaustive OpenAlex census of all 156 unique works citing those 7 foundational papers still found **0 / 156** applying length control to RAG or tool triggering.
5. **The community migrated to RL-trained search agents and stopping discipline.** End-to-end search RL ([`Search-R1`, COLM 2025](https://arxiv.org/abs/2503.09516)) evolved toward process/segment credit assignment, abstention preservation, and over-searching penalties: [`OverSearchQA` (EACL 2026)](https://arxiv.org/abs/2601.05503), [`CARL` (NeurIPS 2026 Spotlight)](https://arxiv.org/abs/2605.27788), [`PiCA` (NeurIPS 2026)](https://arxiv.org/abs/2605.09287), [`AdaSearch` (EMNLP 2026)](https://arxiv.org/abs/2512.16883), [`GCA`](https://arxiv.org/abs/2610.23148), [`ParetoPush`](https://arxiv.org/abs/2612.14034), and [`EchoSpec`](https://arxiv.org/abs/2611.20034), evaluated on de-contaminated benchmarks like [`BrowseComp-Plus` (ACL 2026)](https://arxiv.org/abs/2508.06600) and [`SealQA` (ICLR 2026)](https://arxiv.org/abs/2506.01062).

---

## 4. Citation & License

Code in [`scripts/`](scripts/) and [`analysis/`](analysis/) is released under the [MIT License](LICENSE). Please treat the May 2026 manuscript in [`paper/`](paper/) strictly alongside the December 2026 post-mortem findings documented above.
