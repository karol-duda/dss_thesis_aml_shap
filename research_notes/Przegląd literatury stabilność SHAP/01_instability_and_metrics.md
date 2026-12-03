# SHAP / feature-attribution instability under training randomness, Rashomon effect, explanation multiplicity, and stability metrics

Verification legend used throughout:
- **[V-session]** = existence, title, authors, year and venue confirmed in this research session (arXiv abstract page, proceedings page, or journal/DBLP record fetched or returned by search).
- **[V-prior]** = canonical, widely cited reference, cited from established knowledge with its standard URL; NOT re-fetched in this session (the report writer should spot-check before final citation).
- **PR** = peer-reviewed (venue given); **PP** = preprint (no peer-review status confirmed).

Context numbers from the MSc thesis (for comparison): XGBoost x 30 seeds on IEEE-CIS; PR-AUC 0.564 +/- 0.004; Spearman over 440 features = 0.977; top-5 Jaccard of mean-|SHAP| rankings = 0.692.

---

## Q1. Which papers document that equally accurate models (Rashomon set / different seeds) give different SHAP or feature-importance explanations?

### Takeaway
The phenomenon is firmly established: from Breiman's "Rashomon effect" (2001) through model class reliance (Fisher, Rudin & Dominici 2019), variable importance clouds (Dong & Rudin 2020), underspecification (D'Amour et al. 2022), explanatory multiplicity with Shapley values (Brunet et al. NeurIPS 2022) and the Rashomon Importance Distribution (Donnelly et al. NeurIPS 2023). A dense 2025-2026 cluster of preprints (and one NeurIPS 2026 paper) targets SHAP specifically, including gradient-boosting-specific work that already PROPOSES stabilization by aggregating SHAP across independently trained/seeded models (DASH, "Stochastic Retrain"). Seed-averaging/ensembling of explanations is therefore NOT novel per se.

### Cited Findings

**Foundational (Rashomon effect, multiplicity, underspecification)**
- Breiman (2001), "Statistical Modeling: The Two Cultures", *Statistical Science* 16(3):199-231 — introduces the "Rashomon effect": a multitude of different models with about the same error. PR. [V-prior] — [Project Euclid](https://doi.org/10.1214/ss/1009213726)
- Fisher, Rudin & Dominici (2019), "All Models are Wrong, but Many are Useful: Learning a Variable's Importance by Studying an Entire Class of Prediction Models Simultaneously", *JMLR* 20(177):1-81 — defines Model Class Reliance (MCR): the range of permutation-importance across all well-performing models in a class. PR. [V-prior] — [JMLR](https://jmlr.org/papers/v20/18-760.html)
- Dong & Rudin (2020), "Exploring the cloud of variable importance for the set of all good models", *Nature Machine Intelligence* 2(12):810-824 — Variable Importance Cloud (VIC) = joint set of variable-importance vectors over the Rashomon set; VIC diagrams for visualization. PR. [V-session] — [Nature MI DOI](https://dx.doi.org/10.1038/s42256-020-00264-0); [arXiv 1901.03209](https://www.arxiv.org/abs/1901.03209)
- Ning et al., "Shapley variable importance clouds for interpretable machine learning" (follow-up pooling Shapley importance across good models) — existence confirmed via arXiv listing; venue not checked in-session (published in *Patterns*, 2022, per prior knowledge — spot-check). [V-session for arXiv] — [arXiv 2110.02484](https://arxiv.org/pdf/2110.02484)
- Marx, Calmon & Ustun (2020), "Predictive Multiplicity in Classification", *ICML 2020* (PMLR 119) — defines ambiguity/discrepancy: competing near-optimal models assign conflicting predictions. Concerns predictions, not explanations. PR. [V-prior] — [PMLR](https://proceedings.mlr.press/v119/marx20a.html)
- D'Amour et al. (2022), "Underspecification Presents Challenges for Credibility in Modern Machine Learning", *JMLR* 23(226):1-61 (arXiv 2011.03395, 2020) — pipelines that differ only in random seed etc. give equally good i.i.d. performance but divergent behavior under shift. PR. [V-prior] — [JMLR](https://jmlr.org/papers/v23/20-1335.html)
- Rudin et al. (2024), "Amazing Things Come From Having Many Good Models", ICML 2024 position paper (Rashomon perspective). PR. [V-prior; spot-check] — [arXiv 2407.04846](https://arxiv.org/abs/2407.04846)
- Brunet, Anderson & Zemel (2022), "Implications of Model Indeterminacy for Explanations of Automated Decisions", *NeurIPS 2022* — model indeterminacy produces **explanatory multiplicity** for Shapley-value explanations on 3 risk-assessment datasets; predictive multiplicity and epistemic uncertainty are NOT reliable indicators of explanatory multiplicity. PR. [V-session] — [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2022/hash/33201f38001dd381aba2c462051449ba-Abstract.html)
- Ley et al. (2023), "Consistent Explanations in the Face of Model Indeterminacy via Ensembling" — follow-up proposing ensembling to improve explanation consistency (stabilization by ensembling — directly relevant prior art). Status: arXiv; venue not confirmed in-session. PP. [V-session] — [arXiv 2306.06193](https://arxiv.org/abs/2306.06193)
- Laberge, Pequignot, Mathieu, Khomh & Marchand (2023), "Partial Order in Chaos: Consensus on Feature Attributions in the Rashomon Set", *JMLR* 24(364):1-50 — instead of a total ranking, reports a partial order of feature importance that holds for ALL models in the Rashomon set (features can be incomparable). Covers additive regression, kernel ridge, random forests (not boosting). PR. [V-session] — [JMLR](https://www.jmlr.org/papers/v24/23-0149.html)
- Donnelly, Katta, Rudin & Browne (2023), "The Rashomon Importance Distribution: Getting RID of Unstable, Single Model-based Variable Importance", *NeurIPS 2023* (spotlight) — builds a CDF of variable importance across the Rashomon set, combined with bootstrap resampling; gives expected VI, IQR, credible regions; convergence guarantees. PR. [V-session] — [NeurIPS poster](https://neurips.cc/virtual/2023/poster/71545); [arXiv 2309.13775](https://arxiv.org/abs/2309.13775)

**Disagreement between explainers (related, different source of variation)**
- Krishna, Han, Gu, Wu, Jabbari & Lakkaraju, "The Disagreement Problem in Explainable Machine Learning: A Practitioner's Perspective", *TMLR* (arXiv 2202.01602, v6 Apr 2025) — disagreement across explanation METHODS for the same model; defines feature agreement, rank agreement, sign agreement, signed rank agreement, rank correlation, pairwise rank agreement (top-k based). PR (TMLR). [V-session] — [arXiv](https://arxiv.org/abs/2202.01602)
- Schwarzschild et al. (2023), "Reckoning with the Disagreement Problem: Explanation Consensus as a Training Objective" — adds a consensus loss during training; formalizes Krishna metrics. Venue: AIES 2023 per prior knowledge (spot-check). [V-session for arXiv] — [arXiv 2303.13299](https://arxiv.org/abs/2303.13299)

**2025-2026 SHAP-specific explanation-multiplicity work**
- Hwang, Lee, Rosenblatt, Whang & Stoyanovich (2026), "Explanation Multiplicity in SHAP: Characterization and Assessment", arXiv 2601.12654 (v1 19 Jan 2026; v3 7 Oct 2026). **Accepted at NeurIPS 2026, Evaluations & Datasets Track** (per arXiv comments; NeurIPS 2026 poster page exists). PR (accepted). [V-session] — [arXiv](https://arxiv.org/abs/2601.12654); [NeurIPS poster](https://neurips.cc/virtual/2026/poster/139691)
  - SHAP outputs vary across reruns even with fixed input, task and trained model (sampling estimators: KernelSHAP, LeverageSHAP); recommends treating single-run SHAP as a sample from a distribution.
  - **Dual-seed protocol** separates model-induced (training) vs explainer-induced variability: model-induced disagreement generally larger on smaller datasets, explainer-induced larger on larger datasets.
  - Metric hierarchy: magnitude-based (L2), rank-based, set-based; **L2 can look stable while rank/set metrics reveal churn in the top features, including the top-1** — closely parallels the thesis finding.
  - Null baselines: randomized **Dirichlet** and **Mallows** null models to calibrate "expected by chance" disagreement.
  - Background-compression findings: CTE does not remove rank-level multiplicity; K-Means backgrounds reduce run-to-run variance but can diverge from the empirical-distribution reference.
  - Model classes used not stated in abstract (not confirmed whether XGBoost/TreeSHAP included — check full text).
- Bensmail (2025-2026), "EvoXplain: When Machine Learning Models Agree on Predictions but Disagree on Why", arXiv 2512.22240 (v1-v4). Treats explanations from repeated training runs as samples; tests whether they form one or several explanatory clusters (modes); Adult Income, Breast Cancer. PP. [V-session] — [arXiv v1 HTML](https://arxiv.org/html/2512.22240v1)
  - NOTE: a search result shows the latest PDF of 2512.22240 under a different title, "Same Accuracy, Different Gene Panels: How the Hyperparameter Grid Chooses the Reported Explanation" — the paper appears to have been retitled/refocused (hyperparameter-grid-driven explanation choice). Cite the specific version used. — [arXiv PDF](https://arxiv.org/pdf/2512.22240)
- Thackshanaramana B. (2026), "Hypothesis Class Determines Explanation: Why Accurate Models Disagree on Feature Attribution", arXiv 2603.15821 (16 Mar 2026). "Explanation Lottery": prediction equivalence does not imply explanation equivalence; within-class model pairs agree strongly, cross-class pairs (tree vs linear) much less; 24 datasets, 93,510 pairwise comparisons; proposes an Explanation Reliability Score (per-instance). PP. [V-session; exact subtitle from search snippet — spot-check] — [arXiv](https://arxiv.org/abs/2603.15821)
- Caraker, Arnold & Rhoads (2026), "First-Mover Bias in Gradient Boosting Explanations: Mechanism, Detection, and Resolution", arXiv 2603.22346 (v1 22 Mar 2026, v2 6 Apr 2026; v2 comment: major revision for **TMLR** — i.e., under review, not accepted). PP. [V-session] — [arXiv](https://arxiv.org/abs/2603.22346); code [GitHub dash-shap](https://github.com/DrakeCaraker/dash-shap)
  - Mechanism: sequential residual fitting in gradient boosting concentrates SHAP importance on early-split ("first-mover") features among collinear groups -> seed-dependent rankings.
  - Larger single models are *less* reproducible; model independence removes the bias.
  - **Stabilization methods proposed: DASH (Diversified Aggregation of SHAP across independently fit models) and "Stochastic Retrain" (seed-averaging)** — both restore stability (e.g., stability ~0.977 vs 0.958 single best at rho=0.9; Breast Cancer 0.376 -> 0.925).
  - Diagnostics: Feature Stability Index (FSI), Importance-Stability plot, crossed ANOVA decomposing variance into model vs data (model-dominated 40.6% -> data-dominated 73.6% under DASH).
- Caraker, Arnold & Rhoads (2026), "The Attribution Impossibility: No Feature Ranking Is Faithful, Stable, and Complete Under Collinearity", arXiv 2605.21492 (v1, 66 pp., 305 Lean 4 theorems). PP. [V-session] — [arXiv](https://arxiv.org/abs/2605.21492)
  - Impossibility theorem: under collinearity no ranking is simultaneously faithful, stable and complete; for collinear pairs ranking is a coin flip; attribution ratio grows as 1/(1-rho^2) for gradient boosting.
  - 68% of 77 public datasets show attribution instability.
  - Claims DASH is Pareto-optimal among unbiased aggregations and reaches the Cramer-Rao bound; gives ensemble-size formula; trade-off = reports ties for symmetric features.
  - States XGBoost without row/column subsampling is deterministic across seeds — a stochastic source (subsample/colsample) is needed for seed-induced Rashomon variation (relevant to interpreting the thesis setup).
  - Conditional SHAP does not escape the problem when features have equal causal effect.

**Applied / domain studies (seed-retraining with tree ensembles)**
- "SHAP Stability in Credit Risk Management: A Case Study in Credit Card Default Model", *Risks* (MDPI) 13(12):238, 2025 — 100 XGBoost models with different seeds; **dominant and negligible features rank consistently, mid-importance features drive most instability**. PR (MDPI journal). [V-session via DOI/search; full page returned HTTP 403, authors not confirmed] — [DOI](https://doi.org/10.3390/risks13120238)
- Ballegeer, Bogaert & Benoit (2025), "Evaluating the stability of model explanations in instance-dependent cost-sensitive credit scoring", *European Journal of Operational Research* 326(3):630-640 (arXiv 2509.01409) — cost-sensitive classifiers improve cost-efficiency but give significantly less stable SHAP/LIME explanations; **instability worsens as class imbalance increases** (controlled resampling). PR. [V-session] — [arXiv](https://arxiv.org/abs/2509.01409); DOI 10.1016/j.ejor.2025.05.039
- Balfaqih & Arief (2026), "A Reliability Study of Explainable AI for Freight Mode Classification", arXiv 2611.15716 (11 Nov 2026). PP. [V-session] — [arXiv](https://arxiv.org/abs/2611.15716) (details under Q3)
- "On the Trustworthiness of Tree Ensemble Explainability Methods", arXiv 2110.00086 (2021) — compares stability/accuracy of tree-ensemble explanation methods; reports SHAP stability gains seen for XGBoost not replicated for GBM/RF. PP; authors not confirmed in-session. — [arXiv](https://arxiv.org/html/2110.00086.pdf)

### Inferences
- The core empirical claim of the thesis (seed-induced top-k SHAP instability at constant accuracy) is a confirmation of an established phenomenon, not a new discovery; its value is the fraud/IEEE-CIS, high-dimensional (440 features), imbalanced setting and the Spearman-vs-top-k contrast.
- "Average SHAP across seeds/models" as a stabilizer is already proposed (Ley et al. 2023 ensembling; DASH / Stochastic Retrain 2026; RID 2023 for VI distributions; Laberge 2023 partial orders). A new method would have to differ, e.g. by: (a) targeting top-k set stability explicitly (rank-aware aggregation, top-k consensus with uncertainty, Mallows-type models); (b) cost-awareness (fewer retrains, single-model diagnostics); (c) handling class imbalance/weighting; (d) high-dimensional correlated fraud features (feature grouping before ranking); (e) a calibrated test of whether a top-k set is reliably distinguished from chance (Hwang et al. null models are a starting point).
- DASH's claims (Pareto-optimality, Cramer-Rao) are from an unreviewed preprint by one group; they are the most direct competitor and must be discussed and ideally used as a baseline.

### Gaps
- Full text of Hwang et al. not read: unknown whether XGBoost/TreeSHAP (exact, no explainer sampling noise) was included.
- Authors of the MDPI *Risks* paper and the 2110.00086 paper not confirmed (403/not fetched).
- Ley et al. 2306.06193 venue not confirmed in-session.
- Classic references marked [V-prior] were not re-fetched.

---

## Q2. Which stability/robustness metrics and evaluation frameworks exist, and which separate model-retraining instability from explainer sampling noise?

### Takeaway
Metrics fall into (i) local/input-perturbation robustness (Lipschitz estimates, Alvarez-Melis & Jaakkola 2018; relative stability, Agarwal et al. 2022; Quantus and OpenXAI toolkits), and (ii) agreement metrics between explanations (top-k feature/rank agreement — Krishna et al.; Jaccard; Spearman/Kendall; RBO). Most toolkits measure robustness to INPUT perturbation, not to model retraining. Only a few recent works explicitly decompose retraining vs explainer noise: Hwang et al. (dual-seed protocol, NeurIPS 2026) and Caraker et al. (crossed ANOVA model vs data).

### Cited Findings
- Alvarez-Melis & Jaakkola (2018), "On the Robustness of Interpretability Methods", ICML 2018 Workshop on Human Interpretability (arXiv 1806.08049) — local Lipschitz-constant estimate of explanations under input perturbation. Workshop paper. [V-prior] — [arXiv](https://arxiv.org/abs/1806.08049)
- Alvarez-Melis & Jaakkola (2018), "Towards Robust Interpretability with Self-Explaining Neural Networks", NeurIPS 2018 — same robustness notion. PR. [V-prior] — [arXiv 1806.07538](https://arxiv.org/abs/1806.07538)
- Agarwal et al. (2022), "Rethinking Stability for Attribution-based Explanations", arXiv 2203.06877 / ICLR 2022 PAIR^2Struct workshop — Relative Input Stability (RIS), Relative Output Stability (ROS), Relative Representation Stability (RRS): change in explanation normalized by change in input / logits / internal representation; RIS upper-bounded by Lipschitz constant x RRS. Workshop. [V-session] — [arXiv](https://arxiv.org/abs/2203.06877)
- Agarwal et al. (2022), "OpenXAI: Towards a Transparent Evaluation of Model Explanations", NeurIPS 2022 Datasets & Benchmarks — benchmark implementing faithfulness, stability (RIS/ROS/RRS), fairness metrics. PR. [V-prior] — [arXiv 2206.11104](https://arxiv.org/abs/2206.11104)
- Hedstrom et al. (2023), "Quantus: An Explainable AI Toolkit for Responsible Evaluation of Neural Network Explanations and Beyond", *JMLR* 24(34):1-11 — robustness category includes Local Lipschitz Estimate, Max-Sensitivity, Avg-Sensitivity, Continuity, RIS/ROS/RRS. PR. [V-prior] — [JMLR](https://jmlr.org/papers/v24/22-0142.html)
- Krishna et al. (TMLR) — top-k **feature agreement** (|top-k overlap|/k), **rank agreement**, sign / signed-rank agreement, rank correlation, pairwise rank agreement; practitioners consider top-k set and order differences as disagreement. [V-session] — [arXiv](https://arxiv.org/abs/2202.01602)
- Webber, Moffat & Zobel (2010), "A Similarity Measure for Indefinite Rankings" (Rank-Biased Overlap, RBO), *ACM TOIS* 28(4) — top-weighted rank similarity; natural middle ground between top-k Jaccard and full Spearman/Kendall. PR. [V-prior] — [DOI](https://doi.org/10.1145/1852102.1852106)
- Hwang et al. (NeurIPS 2026) — magnitude / rank / set metric hierarchy; Dirichlet & Mallows null models as chance baselines; **dual-seed protocol separating model-induced vs explainer-induced variability**. [V-session] — [arXiv](https://arxiv.org/abs/2601.12654)
- Caraker et al. (2026, PP) — Feature Stability Index, Importance-Stability plot, crossed ANOVA attributing variance to model vs data. [V-session] — [arXiv](https://arxiv.org/abs/2603.22346)
- "Feature Attribution Stability Suite: How Stable Are Post-Hoc Attributions?", arXiv 2604.02532 — notes SSIM and Spearman can diverge for the same attribution method. PP; authors/venue not checked. — [arXiv](https://arxiv.org/html/2604.02532)

### Inferences
- For TreeSHAP (exact, path-dependent or interventional with fixed background) explainer sampling noise is ~0, so in the thesis setup almost all variance is retraining-induced; this is a clean setting compared to KernelSHAP studies, but background-set choice still matters for interventional TreeSHAP.
- Recommended metric set for the follow-up: top-k Jaccard / Krishna feature & rank agreement at several k, RBO, Kendall tau, Spearman; plus null-model baselines (Hwang et al.) and per-feature rank-variance/FSI-type diagnostics.

### Gaps
- No unified, widely adopted framework for "retraining stability" of global importance; toolkits (Quantus, OpenXAI) focus on input-perturbation robustness of local explanations.
- "Fidelity-stability trade-off" literature not systematically searched here beyond the Attribution Impossibility theorem (faithful vs stable vs complete).

---

## Q3. Has anyone studied the gap between global rank correlation and top-k agreement, or class-weighting effects on explanation stability?

### Takeaway
Yes for the correlation-vs-top-k gap — but only in recent work: Hwang et al. (NeurIPS 2026) show magnitude metrics understate rank/set churn, and a Nov-2026 preprint (freight classification) reports high cross-model Spearman (0.83-0.98) alongside low top-5 Jaccard (~0.44), which is almost exactly the thesis pattern. Class-imbalance effects on explanation stability are studied (Ballegeer et al. EJOR 2025: instability increases with imbalance), but a controlled study of class *weighting* (scale_pos_weight) on seed-induced SHAP stability was not found.

### Cited Findings
- Hwang et al. (2026): L2 distance can understate instability while rank-based metrics show changes in top-ranked features. [V-session] — [arXiv](https://arxiv.org/abs/2601.12654)
- Balfaqih & Arief (2026, PP): per search-result excerpt from the PDF, cross-model Spearman 0.83-0.98 is high mainly because all models agree most of 47 features barely matter; mean top-5 Jaccard ~0.44; the stability ordering of model families reverses between Spearman (linear most stable) and top-5 Jaccard (tree ensembles most stable). NOTE: the arXiv abstract page itself does not mention Spearman/Jaccard; numbers come from the search engine's excerpt of the PDF — verify in full text. — [arXiv PDF](https://arxiv.org/pdf/2611.15716)
- MDPI *Risks* 2025: mid-importance features account for most instability (top and bottom stable) — complementary to the "global correlation masks local churn" argument. — [DOI](https://doi.org/10.3390/risks13120238)
- Ballegeer, Bogaert & Benoit (EJOR 2025): instability of SHAP/LIME worsens with increasing class imbalance; cost-sensitive learners less stable. PR. [V-session] — [arXiv](https://arxiv.org/abs/2509.01409)
- Search-surfaced but unverified items on imbalance/weighting and SHAP: arXiv 2607.14686 ("Class Weighting versus Amount Conditioning in Credit-Card Fraud Detection: A Dollar-Metric Study with a Temporal Explanation Audit" — reports larger month-to-month SHAP movement for fraud cases); a Research Square preprint (rs-10133296) claiming no-rebalancing and class weighting lie on the fidelity Pareto frontier vs resampling; a Springer *AI Review* 2026 review (10.1007/s10462-026-11516-7) describing an "explainability-imbalance paradox". Not fetched — see Unverified list. — [arXiv 2607.14686](https://arxiv.org/abs/2607.14686); [Springer](https://link.springer.com/article/10.1007/s10462-026-11516-7); [Research Square](https://www.researchsquare.com/article/rs-10133296)

### Inferences
- The thesis' "Spearman 0.977 vs top-5 Jaccard 0.692" observation is consistent with, and now independently echoed by, 2026 work; it should be framed as corroboration, with the contribution being scale (440 features), fraud domain, and imbalance.
- An open, apparently unstudied niche: effect of scale_pos_weight / class weighting on seed-induced global SHAP stability for gradient boosting on highly imbalanced data.

### Gaps
- No peer-reviewed paper found that formally analyzes *why* full-rank correlation is dominated by the long tail (e.g., theoretical decomposition of Spearman into head vs tail contributions) for feature importance.
- Class-weighting-specific stability study not found (searched once).

---

## Q4. Studies on tree ensembles / gradient boosting specifically (XGBoost, LightGBM, TreeSHAP)?

### Takeaway
Yes, and increasingly so: gradient-boosting-specific mechanism (first-mover bias under collinearity) and stabilizers (DASH, seed-averaging) were proposed in 2026 preprints; applied XGBoost seed studies exist in credit risk. Laberge et al. and RID cover random forests / other classes but not boosting with seeds.

### Cited Findings
- Caraker et al. 2026 (First-Mover Bias; Attribution Impossibility) — gradient boosting (XGBoost) specific; DASH stabilizer. PP. — [arXiv 2603.22346](https://arxiv.org/abs/2603.22346); [arXiv 2605.21492](https://arxiv.org/abs/2605.21492)
- MDPI *Risks* 2025 — 100 seeded XGBoost models, SHAP ranking stability. PR. — [DOI](https://doi.org/10.3390/risks13120238)
- Lundberg et al. (2020), "From local explanations to global understanding with explainable AI for trees", *Nature Machine Intelligence* 2:56-67 — TreeSHAP (exact, polynomial-time); establishes that TreeSHAP has no sampling noise. PR. [V-prior] — [DOI](https://doi.org/10.1038/s42256-019-0138-9)
- arXiv 2110.00086 "On the Trustworthiness of Tree Ensemble Explainability Methods" — tree-ensemble explanation stability comparison. PP. — [arXiv](https://arxiv.org/html/2110.00086.pdf)
- Laberge et al. JMLR 2023 — Rashomon set of random forests. PR. — [JMLR](https://www.jmlr.org/papers/v24/23-0149.html)

### Inferences
- The most direct prior art for a "new SHAP stabilization method" for XGBoost is DASH (2026, under TMLR review). Novelty must be argued against it, Ley et al. 2023 ensembling, RID 2023, and Laberge 2023 partial orders.
- Potentially novel angles: rank-/top-k-aware aggregation with statistical guarantees on top-k set membership; stabilization at fixed compute (single model, e.g. via perturbation of tree structure or regularization toward explanation consistency for GBDT — Schwarzschild et al. did consensus training only for neural nets); imbalance-aware stabilization; correlated-feature grouping in 440-dim fraud data.

### Gaps
- LightGBM/CatBoost-specific seed-stability studies not found in this session.
- No peer-reviewed GBDT-specific SHAP stabilization method confirmed (DASH is preprint).

---

## Unverified / to spot-check (do not cite without checking)
- arXiv 2607.14686 (class weighting vs amount conditioning in fraud, temporal SHAP audit) — only search snippet.
- Research Square rs-10133296 (imbalance treatments and SHAP fidelity Pareto frontier) — only snippet.
- Springer AI Review 10.1007/s10462-026-11516-7 (explainability-imbalance paradox review) — only snippet.
- arXiv 2604.02532 "Feature Attribution Stability Suite" — authors/venue unknown.
- arXiv 2603.05024 (CIES; SMOTE affects explanation credibility) — only snippet.
- MDPI "Multi-Algorithm Optimization of Explanation Stability in Ensemble Learning for Human Capital Attrition Risk Prediction", *Mathematics* 14(18):3283 (doi 10.3390/math14183283) — snippet only; explicitly optimizes explanation stability in ensembles (possible prior art for stabilization).
- Rudin et al. 2024 ICML position paper and Ning et al. Shapley VIC venue — from prior knowledge.
