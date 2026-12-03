# Methods for stabilizing / quantifying uncertainty of SHAP and feature-attribution explanations

Scope: (a) attribution uncertainty quantification, (b) ensemble / aggregated explanations, (c) stability-aware training / regularization, plus evaluation protocols and a novelty assessment for the follow-up to the MSc thesis (XGBoost, IEEE-CIS, 30 seeds; seed-ensembling SHAP rankings and class weighting improve top-k stability).
Verification status as of 2026-12-03. "Verified" = arXiv abstract page, proceedings page, or venue page checked in this session. Details that come only from search snippets (not a full-page read) are marked "(snippet)".

---

## Q1. Uncertainty quantification for attributions (Bayesian SHAP, CIs for Shapley values, KernelSHAP variance, bootstrap / interval methods, 2023-2026)

### Takeaway
Estimator-level uncertainty is well covered: sampling noise in KernelSHAP/LIME (BayesSHAP, Covert & Lee) and population-level CIs (SPVIM). Interval and bootstrap methods for tree models appeared in 2024-2026 (UbiQTree, interval-valued SHAP, phi-Table), all as preprints. No source I found gives calibrated, retrain-level (seed-level) uncertainty for top-k rankings of boosted trees, evaluated on disjoint seed sets. That is the thesis's exact setting.

### Cited Findings
- **Slack, Hilgard, Singh, Lakkaraju (2021), "Reliable Post hoc Explanations: Modeling Uncertainty in Explainability"**, NeurIPS 2021 (peer-reviewed), arXiv 2008.05030. A Bayesian framework that gives BayesLIME and BayesSHAP (Bayesian KernelSHAP), which output credible intervals for feature importances. It also uses that uncertainty to choose how many perturbations to sample. It targets local, model-agnostic perturbation noise, not retraining variance. — [arXiv](https://arxiv.org/abs/2008.05030); [NeurIPS 2021 poster](https://neurips.cc/virtual/2021/poster/27871)
- **Covert & Lee (2021), "Improving KernelSHAP: Practical Shapley Value Estimation Using Linear Regression"**, AISTATS 2021, PMLR 130:3457-3465 (peer-reviewed). An unbiased KernelSHAP, a variance-reduction technique, convergence detection and uncertainty estimates for the estimator. — [PMLR](https://proceedings.mlr.press/v130/covert21a.html); [arXiv 2012.01536](https://arxiv.org/abs/2012.01536)
- **Williamson & Feng (2020), "Efficient Nonparametric Statistical Inference on Population Feature Importance Using Shapley Values"**, ICML 2020, PMLR 119:10282-10291 (peer-reviewed). The SPVIM estimator samples Θ(n) subsets. The paper derives its asymptotic distribution, which gives valid CIs and hypothesis tests for population (not model-specific) importance. — [PMLR](https://proceedings.mlr.press/v119/williamson20a.html); [arXiv 2006.09481](https://arxiv.org/abs/2006.09481)
- Follow-up on KernelSHAP sampling: "Improving the Sampling Strategy in KernelSHAP", arXiv 2410.04883 (preprint; venue not checked). — [arXiv](https://pdf.arxiv.org/pdf/2410.04883)
- **UbiQTree: Uncertainty Quantification in XAI with Tree Ensembles**, arXiv 2508.09639 (preprint; authors and venue not checked). (snippet) Builds intervals from the spread of SHAP values across sub-models and reads the spread as epistemic uncertainty. This is the closest preprint to the thesis's tree-ensemble setting. — [arXiv](https://arxiv.org/html/2508.09639)
- **UbiQVision: Quantifying Uncertainty in XAI for Image Recognition**, arXiv 2512.20288 (preprint; snippet). The image-domain counterpart of UbiQTree. — [arXiv](https://arxiv.org/html/2512.20288)
- **Zhu, Nguyen, Masson, Destercke (2026), "Interval-valued SHAP in Tree-Based Models"**, arXiv 2610.11953, submitted 8 Oct 2026, v1 only, no venue (preprint). Uses an imprecise Dirichlet model: adds a few unannotated instances to tree leaves and computes interval-valued Shapley values (pessimistic and averaging variants) for decision trees and random forests, with no retraining. It also extends to Banzhaf values. The abstract lists no code link. The search snippet adds that the intervals were checked against bootstrap-retraining variability. — [arXiv](https://arxiv.org/abs/2610.11953)
- **Chiaburu et al. (2024), "The Distributional Uncertainty of the SHAP Score in Explainable Machine Learning"**, arXiv 2401.12731 (snippet; venue not checked). Treats the data distribution as uncertain and computes the range of SHAP values over an uncertainty region. — [arXiv](https://arxiv.org/html/2401.12731)
- **"Uncertainty in Additive Feature Attribution methods"**, arXiv 2311.17446 (snippet; preprint). Compares uncertainty measures across LIME and KernelSHAP and builds on BayesSHAP. — [arXiv](https://arxiv.org/html/2311.17446)
- **"phi-Table: A Statistical Explanation for Global SHAP"**, arXiv 2512.07578 (snippet; preprint). Adds surrogate-regression standard errors and CIs to the top-k global SHAP features. The CIs are explicitly conditional on the SHAP-selected set, not unconditional inference. — [arXiv](https://arxiv.org/abs/2512.07578)
- **Rashomon Importance Distribution (RID)** (see Q2) gives credible regions and interquartile ranges for variable importance across the set of good models. It is uncertainty quantification at the model-multiplicity level. — [NeurIPS 2023 paper](https://papers.neurips.cc/paper_files/paper/2023/file/1403ab1a427050538ec59c7f570aec8b-Paper-Conference.pdf)

### Inferences
- Existing UQ work splits into three levels: (i) estimator noise (BayesSHAP, Covert & Lee), (ii) population or statistical inference (SPVIM), and (iii) model or data perturbation (UbiQTree, interval-valued SHAP, RID). The thesis's seed variance belongs to level (iii). Level (iii) is the least mature and almost all preprints.
- Room for novelty: moderate. Untouched parts include rank-level uncertainty, for example CIs on top-k membership or rank-position intervals built from seed or bootstrap ensembles, with coverage checked on held-out seeds, for gradient-boosted trees on imbalanced data. Conformal-style coverage guarantees for attribution rankings across retrains are also untouched.

### Gaps
- I found no conformal-prediction method for SHAP rankings across retrains. I ran no targeted search for "conformal Shapley", so absence is not confirmed.
- I did not verify the authors or venues of UbiQTree, 2401.12731, 2311.17446 or 2512.07578 (snippets only).

---

## Q2. Aggregation: seed/bootstrap ensembling, DASH, Rashomon-set methods, consensus orders

### Takeaway
Averaging attributions over many good models is an established idea (Rashomon-set work from 2019 onward). Plain seed-averaging for gradient boosting is now explicitly proposed and benchmarked in the 2026 DASH preprints, which state that seed-averaging matches DASH on stability alone. Plain seed-ensembling is therefore no longer a novel contribution on its own. The DASH papers are unreviewed preprints.

### Cited Findings
**DASH (Caraker et al.), verified:**
- **Caraker, Arnold, Rhoads, "First-Mover Bias in Gradient Boosting Explanations: Mechanism, Detection, and Resolution"**, arXiv 2603.22346. v1 22 Mar 2026; v2 6 Apr 2026, with the comment "Major revision for TMLR". Preprint: under review, not accepted as far as I can verify.
  - Claims: sequential residual fitting in gradient boosting concentrates SHAP importance path-dependently among collinear features ("first-mover bias"), and scaling up a single model worsens reproducibility.
  - Remedy: model independence fixes it. Both DASH and simple seed-averaging restore stability, for example from 0.376 to 0.925 on Breast Cancer.
  - Diagnostics: a Feature Stability Index and an Importance-Stability Plot.
  - v2 adds 50-repetition experiments, a crossed ANOVA and a LIME demo.
  - Links: [arXiv](https://arxiv.org/abs/2603.22346); [PDF](https://arxiv.org/pdf/2603.22346)
- From the same paper (snippet): "for stability alone, seed averaging suffices"; "Stochastic Retrain" achieves stability equivalent to DASH; a single ensemble's explanation does not fix the instability. — [PDF](https://arxiv.org/pdf/2603.22346)
- **Caraker, Arnold, Rhoads, "The Attribution Impossibility: No Feature Ranking Is Faithful, Stable, and Complete Under Collinearity"**, arXiv 2605.21492 (preprint, no venue).
  - Claim: no feature ranking can be faithful, stable and complete under collinearity. For collinear pairs the ranking is effectively a coin flip.
  - The impossibility is quantified for four model classes, and DASH ensemble averaging is proposed as the resolution.
  - Survey: instability in 68% of 77 public datasets.
  - Conclusion: SHAP-based proxy-discrimination audits are unreliable under collinearity.
  - Comments field: "66 pages, 12 figures, 305 Lean 4 theorems". Lean code: github.com/DrakeCaraker/dash-impossibility-lean.
  - Links: [arXiv](https://arxiv.org/abs/2605.21492)
  - **Discrepancies:** (1) The abstract page shows v1 submitted "8 April 2026", which conflicts with a 2605.* (May 2026) arXiv ID. Re-check this before citing. (2) The DASH README cites "248 theorems, 0 unproved gaps", while the arXiv comment says 305. (3) A search snippet calls DASH "provably optimal among unbiased aggregations". That is an unreviewed claim.
- **Repo github.com/DrakeCaraker/dash-shap** exists. MIT licence; 3 stars, 0 forks, 648 commits, 7 open PRs at time of check.
  - The README expands DASH as "Diversified Aggregation for **Stable Hypotheses**", not "of SHAP" as in the arXiv abstract. Cite the paper's wording.
  - Pipeline:
    1. Train M independent XGBoost models with random hyperparameters and restricted feature access. Forced low `colsample_bytree` is the main diversity mechanism, per an ablation.
    2. Keep models within ε of the best validation score.
    3. Pick a diverse subset by greedy MaxMin.
    4. Average TreeSHAP over that subset.
    5. Run diagnostics: FSI, importance-stability plots, sign stability, MI pre-screening.
  - The README says the paper is "under review at TMLR" and gives a Zenodo DOI 10.5281/zenodo.19060132.
  - Link: [GitHub](https://github.com/DrakeCaraker/dash-shap)

**Rashomon-set / multiplicity methods (peer-reviewed):**
- **Donnelly, Katta, Rudin, Browne (2023), "The Rashomon Importance Distribution: Getting RID of Unstable, Single Model-based Variable Importance"**, NeurIPS 2023 spotlight (peer-reviewed), arXiv 2309.13775.
  - Method: a distribution of variable importance over the set of good models, stable across the data distribution (bootstrap). It yields a CDF, expected VI, IQR and credible regions.
  - Code: jdonnelly36/Rashomon_Importance_Distribution.
  - Author order differs between arXiv and Duke Scholars; Donnelly and Katta are equal contributors.
  - Links: [NeurIPS paper](https://papers.neurips.cc/paper_files/paper/2023/file/1403ab1a427050538ec59c7f570aec8b-Paper-Conference.pdf); [arXiv](https://arxiv.org/abs/2309.13775v3)
- **Laberge, Pequignot, Mathieu, Khomh, Marchand (2023), "Partial Order in Chaos: Consensus on Feature Attributions in the Rashomon Set"**, JMLR 24(364) (peer-reviewed), arXiv 2110.13369.
  - Keeps only the importance statements that every model in the ε-Rashomon set agrees on, which gives a partial order. Features the models disagree about stay incomparable.
  - Proves the partial-order relations hold in the total rankings of Shaikhina et al. and Schulz et al.
  - Covers additive regression, kernel ridge and random forests, **not gradient boosting**.
  - Links: [JMLR](https://www.jmlr.org/papers/v24/23-0149.html); [arXiv](https://arxiv.org/abs/2110.13369)
- **Dong & Rudin, "Variable Importance Clouds: A Way to Explore Variable Importance for the Set of Good Models"**, arXiv 1901.03209 (v1 Jan 2019, revised Feb 2020). Maps each variable to its importance for every good model. Published in Nature Machine Intelligence 2020 according to my prior knowledge; **I did not confirm the venue this session**. — [arXiv](https://arxiv.org/pdf/1901.03209)
- **Zuin & Veloso, "'A 6 or a 9?': Ensemble Learning Through the Multiplicity of Performant Models and Explanations"**, arXiv 2509.09073 (v1 11 Sep 2025, v2 12 Oct 2025). The comment says ACM TKDD, September 2025, DOI 10.1145/3767735 (peer-reviewed journal as stated by the authors).
  - The "Rashomon Ensemble" groups models by performance and by explanations, then builds diverse, accurate ensembles.
  - The aim is predictive robustness (up to +0.20 AUROC), **not explanation stability**. No code link.
  - Link: [arXiv](https://arxiv.org/abs/2509.09073)

**Empirical / practitioner evidence on averaging:**
- "On the Trustworthiness of Tree Ensemble Explainability Methods", arXiv 2110.00086 (snippet). Perturbing hyperparameters drops feature-importance correlation to about 70-80%. — [arXiv](https://arxiv.org/html/2110.00086.pdf)
- A SHAP GitHub discussion recommends averaging per-base-model SHAP values and grouping correlated features under multicollinearity. This is informal, not peer-reviewed. — [GitHub discussion #4071](https://github.com/shap/shap/discussions/4071)
- "A Reliability Study of Explainable AI for Freight Mode Classification", arXiv 2611.15716 (snippet). Top-5 features are more reproducible than full rankings in tree models. — [arXiv](https://arxiv.org/pdf/2611.15716)
- "Stable rankings, unstable shortlists: A cross-algorithm stability audit of SHAP feature attributions in composition-based band gap prediction" (ScienceDirect, 2026; journal not checked). Across 45 models, rankings vary with seed and algorithm, partly because of redundant descriptors. — [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S2949822826014553)
- "Does Class Imbalance Undermine SHAP Explanations? A Multi-Domain Empirical Study of Feature Attribution Stability" (ResearchGate entry only; authors, venue and content not verified). It is **directly adjacent to the thesis's class-weighting finding** and should be read in full. — [ResearchGate](https://www.researchgate.net/publication/404129962_Does_Class_Imbalance_Undermine_SHAP_Explanations_A_Multi-Domain_Empirical_Study_of_Feature_Attribution_Stability)

**Reference/background-set optimization:**
- Yuan et al., "An Empirical Study of the Effect of Background Data Size on the Stability of SHAP for Deep Learning Models", ICLR 2023 Tiny Paper, arXiv 2204.11351 (peer-reviewed workshop-level track). On MIMIC-III, SHAP values and rankings fluctuate with small random backgrounds, and the fluctuation shrinks as the background grows. The authors give no formal rule for the optimal size. — [arXiv](https://arxiv.org/abs/2204.11351); [OpenReview](https://openreview.net/pdf?id=L38bbHmRKx)
- arXiv 2501.06099, "Explaining Deep Learning-based Anomaly Detection in Energy Consumption Data by Focusing on Contextually Relevant Data" (preprint). Chooses the background by contextual similarity, which lowers SHAP variability. Results are mixed across methods and datasets. — [arXiv](https://arxiv.org/abs/2501.06099)

### Inferences
- **Multi-model / seed aggregation: low novelty.** DASH (2026) explicitly covers XGBoost plus TreeSHAP plus seed-averaging plus diversity selection, with stability diagnostics. RID and Laberge cover Rashomon-set aggregation. A follow-up must position itself against DASH. Possible angles:
  - (i) real high-dimensional, imbalanced fraud data (IEEE-CIS), where DASH appears to use small benchmarks such as Breast Cancer, per the abstract;
  - (ii) the interaction of aggregation with class weighting or imbalance;
  - (iii) top-k rather than global stability, measured on disjoint seed ensembles;
  - (iv) independent replication of DASH's claim that seed-averaging is as good as DASH.
- **Rank aggregation / consensus partial orders: moderate novelty for GBDTs.** Laberge's partial orders exclude gradient boosting. A partial-order or "incomparable set" output for XGBoost top-k (for example, reporting top-k as a set with ties) is a plausible gap.
- **Background-set optimization: limited relevance.** It matters little for path-dependent TreeSHAP, which the thesis likely uses, and more for interventional TreeSHAP or KernelSHAP. There is room for novelty but little impact unless interventional SHAP is used.
- **Correlated-feature grouping:** I found it only as practitioner advice and as the motivating problem in DASH and the impossibility paper. Grouped or cluster-level SHAP for stability, with a principled grouping and an evaluation of stability against faithfulness, may still have room. This was not searched in depth (see Gaps).

### Gaps
- I could not confirm TMLR acceptance of 2603.22346. As of the last arXiv version (6 Apr 2026) it was "under review".
- The DASH evaluation protocol is not fully known. The README points to REPRODUCE.md and a benchmarks doc, which I did not read. I could not confirm whether DASH uses disjoint model sets to compute stability.
- Dong & Rudin's venue (Nature MI 2020) is unconfirmed this session.
- I did not run a dedicated search on grouped Shapley values, Owen values or hierarchical SHAP for correlated features.
- I did not search for adaptive SHAP weighting (weighting models by validation performance or by explanation agreement). DASH's ε-filter and MaxMin selection are the closest relatives found.

---

## Q3. Stability-aware training / regularization

### Takeaway
Explanation regularization exists for differentiable models (RRR 2017, PEAR 2023) and, in one 2025 preprint, for tree models (SHAP-guided regularization). None of these targets **cross-retrain (seed) stability of SHAP rankings** for gradient boosting, and none is evaluated with disjoint retrains. This is the most open of the three areas, but it is technically hard for non-differentiable GBDTs.

### Cited Findings
- **Ross, Hughes, Doshi-Velez, "Right for the Right Reasons: Training Differentiable Models by Constraining their Explanations"**, arXiv 1703.03717 (v1 10 Mar 2017). Penalizes input-gradient explanations on annotated irrelevant regions. The arXiv page lists no venue. IJCAI 2017 per my prior knowledge, **unconfirmed this session**. — [arXiv](https://arxiv.org/abs/1703.03717)
- **Schwarzschild, Cembalest, Rao, Hines, Dickerson, "Reckoning with the Disagreement Problem: Explanation Consensus as a Training Objective"**, arXiv 2303.13299 (23 Mar 2023; no venue on arXiv, so preprint unless confirmed otherwise).
  - The PEAR loss penalizes disagreement between a pair of explainers during training.
  - Results: consensus improves on unseen data and on explainers not in the loss; the authors report the consensus-accuracy trade-off.
  - It targets agreement between explainers, not between retrains.
  - Link: [arXiv](https://arxiv.org/abs/2303.13299)
- **Saadallah (2025), "SHAP-Guided Regularization in Machine Learning Models"**, arXiv 2507.23665 (preprint, no venue, no code). Entropy-based penalties on TreeSHAP attributions promote sparse, concentrated attributions that are stable across samples. It starts with tree models. The abstract does not describe the stability evaluation protocol. — [arXiv](https://arxiv.org/abs/2507.23665)
- **"On Minimizing the Impact of Dataset Shifts on Actionable Explanations"**, arXiv 2306.06716 (snippet). Attributions are not stable across random seeds. Lower curvature and weight decay raise explanation stability on retraining, with smaller gains for retraining than for fine-tuning. Evidence covers neural networks. — [arXiv](https://arxiv.org/abs/2306.06716)
- **"Consistent Evidence, Robust Recognition: Faithful Attribution Regularization under Geometric Transformations"**, arXiv 2607.23835 (preprint, snippet). An attribution-stability regularizer for ViTs under geometric transforms, at a small accuracy cost. — [arXiv](https://arxiv.org/abs/2607.23835)
- **"Multi-Algorithm Optimization of Explanation Stability in Ensemble Learning for Human Capital Attrition Risk Prediction"**, Mathematics (MDPI) 14(18):3283, DOI 10.3390/math14183283 (journal; content not read, snippet only). It appears to optimize explanation stability in tree or ensemble learners. **Read before claiming novelty for stability-aware tuning of ensembles.** — [DOI](https://doi.org/10.3390/math14183283)
- **Meinshausen & Bühlmann, "Stability Selection"**, arXiv 0809.2932. Subsampling combined with a selection algorithm gives finite-sample control of false discoveries, and the randomized Lasso can be selection-consistent where the Lasso is not. JRSS-B 2010 per prior knowledge, **venue unconfirmed this session**. This is the classical template for counting how often a feature lands in the top-k across subsamples. — [arXiv](https://arxiv.org/abs/0809.2932)
- "Stability Selection via Variable Decorrelation", arXiv 2505.20864 (preprint; title from search only). It targets correlated features within stability selection. — [arXiv](https://arxiv.org/pdf/2505.20864)

### Inferences
- **Stability-aware regularization for GBDT cross-seed SHAP stability: high novelty, high difficulty.** Possible routes:
  - hyperparameter selection with a stability term, for example a multi-objective search over AUPRC and top-k Jaccard across seeds;
  - feature-subsampling or column-sampling constraints, given DASH's finding that low `colsample_bytree` drives diversity;
  - distillation of a seed-ensemble explanation into a single model.

  The MDPI 2026 paper may already cover multi-objective stability tuning and must be checked.
- **Rank stabilization via a stability-selection framing** (top-k selection probabilities across seeds plus an error-control bound) is a natural, under-exploited bridge between Meinshausen & Bühlmann and SHAP. I found no paper applying stability-selection error control to SHAP top-k across retrains, but I did not search for one specifically.

### Gaps
- I could not verify the venues of RRR (IJCAI 2017) or Stability Selection (JRSS-B 2010) this session.
- I have not read the MDPI 2026 paper (10.3390/math14183283). It is a potential direct competitor for "stability-aware tuning".
- I found no tree-specific consistency loss across retrains, and no search was targeted at "consistency loss across retrains for boosting".

---

## Q4. Evaluation protocols and guards against trivial stability

### Takeaway
Most methods measure stability as agreement between repeated runs or ensembles, and few explicitly guard against trivial stability (constant or uninformative attributions). The impossibility paper frames the trade-off formally (faithful vs stable vs complete). Laberge's partial orders avoid false stability by leaving pairs incomparable. RID and the regularizers rely on accuracy or Rashomon constraints, not on an explicit fidelity check.

### Cited Findings
- DASH constrains fidelity indirectly: only models within ε of the best validation score are kept. Diagnostics (FSI, Importance-Stability Plot, sign stability) work without ground truth. Experiments use 50 repetitions and a crossed ANOVA. — [arXiv 2603.22346](https://arxiv.org/abs/2603.22346); [GitHub](https://github.com/DrakeCaraker/dash-shap)
- The Attribution Impossibility formalizes that faithfulness, stability and completeness cannot all hold under collinearity. A ranking can be made stable only by giving up faithfulness (for example, constant or tied ranks) or completeness. This is the theoretical basis for guarding against trivial stability. — [arXiv 2605.21492](https://arxiv.org/abs/2605.21492)
- Laberge et al. report only consensus relations and leave contested pairs incomparable. Reported orders are guaranteed to hold for every ε-good model, so there are no spurious total orders. — [JMLR](https://www.jmlr.org/papers/v24/23-0149.html)
- RID restricts to the Rashomon set (accuracy constraint) and bootstraps the data. — [NeurIPS 2023](https://papers.neurips.cc/paper_files/paper/2023/file/1403ab1a427050538ec59c7f570aec8b-Paper-Conference.pdf)
- PEAR reports the consensus-accuracy trade-off explicitly, which is a partial guard. — [arXiv 2303.13299](https://arxiv.org/abs/2303.13299)
- Interval-valued SHAP reportedly validates its intervals against bootstrap-retraining variability (snippet). — [arXiv 2610.11953](https://arxiv.org/abs/2610.11953)
- "Rethinking Stability for Attribution-based Explanations", arXiv 2203.06877, argues that stability measured only against input perturbations is limited and proposes broader notions. — [arXiv](https://arxiv.org/abs/2203.06877)
- "Reliable Explanations or Random Noise? A Reliability Metric for XAI", arXiv 2602.05082 (preprint). Defines "model-evolution consistency": explanations should stay stable across retraining when predictive behaviour changes little. — [arXiv](https://arxiv.org/abs/2602.05082)

### Inferences
- I found no paper among those checked that evaluates stability on **disjoint ensembles**, i.e. aggregate A from seeds 1-15 and aggregate B from seeds 16-30, then compare. This is the correct protocol for testing aggregated explanations, because comparing overlapping ensembles inflates stability. It is a cheap methodological contribution the follow-up can claim, pending a full read of the DASH REPRODUCE.md.
- Explicit trivial-stability controls are rare. Examples: a constant-attribution or random-tie baseline, a fidelity metric such as deletion/insertion AUC or a ground-truth synthetic feature, and a permutation-null baseline for top-k overlap. A protocol that pairs stability with fidelity and null baselines would be a defensible contribution.

### Gaps
- Full evaluation sections of DASH, UbiQTree, SHAP-guided regularization and interval-valued SHAP were not read. Claims about their protocols rest on abstracts and READMEs.

---

## Methods table

| Method | Stabilizes / quantifies | Model class | Evaluation (as known) | Peer-reviewed? |
|---|---|---|---|---|
| BayesSHAP/BayesLIME (Slack et al. 2021) | Estimator (perturbation) noise; credible intervals | Model-agnostic, local | Interval calibration, sample-size selection | Yes, NeurIPS 2021 |
| Improved KernelSHAP (Covert & Lee 2021) | KernelSHAP variance; convergence; uncertainty | Model-agnostic | Variance and convergence vs. exact SV | Yes, AISTATS 2021 |
| SPVIM (Williamson & Feng 2020) | Population VI with CIs and tests | Model-agnostic (population) | Asymptotic coverage; simulations | Yes, ICML 2020 |
| UbiQTree (2025) | Epistemic uncertainty via SHAP spread over sub-models | Tree ensembles | Not read | Preprint (arXiv 2508.09639) |
| Interval-valued SHAP (Zhu et al. 2026) | Robustness intervals for SV under small data changes | DT, RF | vs. bootstrap retrain (snippet) | Preprint (arXiv 2610.11953) |
| Distributional SHAP uncertainty (Chiaburu et al. 2024) | SHAP range under distributional uncertainty | General | Not read | Preprint? (arXiv 2401.12731) |
| phi-Table (2025) | CIs for global top-k SHAP (conditional) | General | Surrogate regression SEs | Preprint (arXiv 2512.07578) |
| RID (Donnelly et al. 2023) | VI distribution over the Rashomon set and bootstrap | Sparse trees and others | Stability across data draws; recovery of true VI | Yes, NeurIPS 2023 |
| Partial Order consensus (Laberge et al. 2023) | Ranking consensus via partial orders | Additive, kernel ridge, RF | Theoretical guarantees; case studies | Yes, JMLR 24 |
| VI Clouds (Dong & Rudin) | VI across good models | Linear, others | Case studies | Venue unconfirmed (Nature MI 2020?) |
| DASH (Caraker et al. 2026) | Seed/model-independence aggregation of SHAP | XGBoost + TreeSHAP (any attribution) | 50 reps, crossed ANOVA, FSI; ε-filter | Preprint, under review at TMLR |
| Attribution Impossibility (Caraker et al. 2026) | Theory: faithful/stable/complete trade-off | 4 model classes | Lean 4 proofs; 77-dataset survey | Preprint |
| Rashomon Ensemble, "A 6 or a 9?" (Zuin & Veloso 2025) | Predictive robustness via explanation-diverse ensembles | General | AUROC | Yes (ACM TKDD per authors) |
| Background-size study (Yuan et al. 2023) | SHAP variability from background sampling | DL (MIMIC-III) | Ranking variability vs. size | ICLR 2023 Tiny Paper |
| Context-aware background (2025) | SHAP variability via background choice | DL anomaly detection | Variability across datasets | Preprint |
| RRR (Ross et al. 2017) | Explanations constrained to annotations | Differentiable | Accuracy and explanation correctness | arXiv; IJCAI 2017 unconfirmed |
| PEAR (Schwarzschild et al. 2023) | Agreement between explainers | Neural (tabular) | Consensus on unseen data vs. accuracy | Preprint |
| SHAP-guided regularization (Saadallah 2025) | Sparse, stable TreeSHAP across samples | Trees (LightGBM) | Not described in abstract | Preprint |
| Curvature/weight-decay (arXiv 2306.06716) | Stability under retraining and shift | NN | Seed and shift experiments | Not checked |
| Stability Selection (Meinshausen & Bühlmann) | Selection frequency with error control | Lasso-type, general | Theory and simulation | arXiv; JRSS-B 2010 unconfirmed |

## Novelty assessment (by candidate direction)
- **Multi-model / seed aggregation:** low. DASH (2026), RID and Laberge cover it, and DASH says seed-averaging is sufficient. A follow-up can still contribute an independent replication on large imbalanced fraud data, a top-k focus, and disjoint-ensemble evaluation.
- **Reference/background-set optimization:** moderate novelty, low relevance for path-dependent TreeSHAP. Mostly empirical deep-learning studies exist.
- **Stability-aware regularization / tuning for GBDT:** high novelty (only Saadallah 2025, a within-model preprint, and possibly MDPI 2026), but hard. Read MDPI 10.3390/math14183283 first.
- **Correlated-feature grouping:** moderate. It is widely recommended, and DASH and the impossibility paper motivate it. I found no rigorous GBDT stability-vs-fidelity study of grouped SHAP (not searched deeply).
- **Adaptive SHAP weighting** (performance- or agreement-weighted aggregation): moderate. The DASH ε-filter and MaxMin selection are adjacent; I found no weighted-aggregation-with-guarantees paper.
- **Rank stabilization** (partial orders, tie-aware top-k, stability-selection error control): moderate to high for GBDT. Laberge excludes boosting, and stability-selection theory has not been applied to SHAP top-k (as far as found).
- **Explanation uncertainty estimation:** moderate. Rank-level, retrain-level UQ with coverage checks on held-out seeds is unaddressed. UbiQTree and interval-valued SHAP are the nearest preprints.
- **Hybrids** (for example, seed ensemble + class weighting + grouped features + rank-level CIs + a trivial-stability guard): the most defensible novelty claim, because no single paper combines imbalance, GBDT, top-k uncertainty and disjoint-ensemble evaluation.

## Unverified / to check
- TMLR decision on arXiv 2603.22346.
- The submission date of arXiv 2605.21492 (8 Apr 2026 vs a 2605 ID) and the Lean theorem count (305 vs 248).
- Venues for Dong & Rudin, Ross et al. and Meinshausen & Bühlmann.
- The content of "Does Class Imbalance Undermine SHAP Explanations?" (ResearchGate) and MDPI math14183283.
- Authors and venues of UbiQTree, phi-Table and 2401.12731.
