# Background/reference data and correlated features in SHAP: sensitivity, impossibility results, grouping (status as of Dec 2026)

Verification legend: **[V]** = existence/venue checked in this session via arXiv / PMLR / NeurIPS / publisher pages. **[PR]** = peer-reviewed (venue given). **[PP]** = preprint. Items recalled from prior knowledge but NOT re-fetched in this session are listed only under "Gaps / unverified" at the end of each section.

---

## Q1. Background-data sensitivity: does the reference distribution change SHAP values, and do any methods optimize the background set?

### Takeaway
Yes. SHAP values are defined relative to a reference distribution, and the choice changes them. This is established theoretically (the "many Shapley values" argument) and has been used adversarially: a stealthily chosen background can hide a feature's importance by up to about 90%. The guidance that exists covers background *size* (bigger is more stable) and *type* (counterfactual, local, or similar-to-query backgrounds). I found no method that optimizes a background set for **stability across retrained models**, so that direction looks open.

### Cited Findings
- **Sundararajan & Najmi (2020), "The many Shapley values for model explanation"**, ICML 2020, PMLR 119:9269–9278 **[PR][V]**. The Shapley value is unique as a solution concept, yet there are many "Shapley values" that differ in how they refer to the model, the training data, and the explanation context, which is the reference/background choice. — [arXiv 1908.08474](https://arxiv.org/abs/1908.08474)
- **Kumar, Venkatasubramanian, Scheidegger & Friedler (2020), "Problems with Shapley-value-based explanations as feature importance measures"**, ICML 2020, PMLR 119:5491–5500 **[PR][V]**. The paper argues that Shapley-based feature importance has mathematical properties that may not match what users expect, including dependence on how absent features are modelled (interventional vs conditional), and that it does not meet human-centric explanation goals. — [arXiv 2002.11097](https://arxiv.org/abs/2002.11097); [ICML 2020 poster](https://icml.cc/virtual/2020/poster/53523)
- **Laberge, Aïvodji, Hara, Marchand & Khomh, "Fool SHAP with Stealthily Biased Sampling"**, ICLR 2023 **[PR][V]**. The attack leaves the model unchanged and picks the background sample so that it stays close to the data distribution and is hard to detect. In a fairness audit it cut the sensitive feature's attribution by up to about 90%. This is direct evidence that the background set is a powerful lever, and that "optimizing" it can be used for manipulation as well as stabilization. — [arXiv 2205.15419](https://arxiv.org/abs/2205.15419); [ICLR 2023 poster](https://iclr.cc/virtual/2023/poster/11807)
- **Yuan et al., "An empirical study of the effect of background data size on the stability of SHAP for deep learning models"**, Tiny Paper at ICLR 2023 **[PR (tiny-paper track)][V]**. On MIMIC-III, SHAP values and rankings fluctuate with small backgrounds and stabilize as the background grows. The authors recommend a pilot run with about 100 samples to estimate cost, which grows roughly linearly with size, and say a formal method for choosing the optimal size "remains unexplored". The study covers deep networks, not trees. — [arXiv 2204.11351](https://arxiv.org/abs/2204.11351)
- **Albini, Long, Dervovic & Magazzeni, "Counterfactual Shapley Additive Explanations" (CoSHAP)**, FAccT 2022 **[PR][V for arXiv; venue from prior knowledge]**. The authors argue the background should be chosen to match the contrastive question being asked, and they use counterfactual points as the background. — [arXiv 2110.14270](https://arxiv.org/abs/2110.14270)
- **InstanceSHAP** (Behaviormetrika, Springer, 2023) **[PR][V via search]**. A background whose distribution is closer to the explained instances gave better explanations. — [Springer link](https://link.springer.com/article/10.1007/s41237-023-00208-z)
- **SHAP documentation, `shap.TreeExplainer`** **[V]**:
  - `feature_perturbation="interventional"` requires a background dataset. Runtime scales linearly with its size, and the docs suggest "anywhere from 100 to 1000 random background samples".
  - `"tree_path_dependent"` needs no background. It uses "the number of training examples that went down each leaf to represent the background distribution".
  - `"auto"` uses interventional when `data` is given and tree_path_dependent otherwise.
  - Practical implication: with path-dependent TreeSHAP, the implicit "background" is the training-data cover of each retrained model, so it changes with every seed. With interventional TreeSHAP, the background is a fixed, explicit set that can be held constant across seeds.
  — [shap.TreeExplainer docs](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html)
- **Laberge & Pequignot, "Understanding Interventional TreeSHAP: How and Why it Works"** (2022) **[PP][V]**. The paper gives the first detailed proof of the interventional TreeSHAP algorithm and C++ implementations (Taylor-TreeSHAP, Partition-TreeSHAP). It is useful for formally analysing background effects in trees. — [arXiv 2209.15123](https://arxiv.org/abs/2209.15123)
- **Amoukou, Salaün & Brunel, "Accurate Shapley Values for explaining tree-based models"**, AISTATS 2022, PMLR 151:2448–2465 **[PR][V]**. TreeSHAP's path-dependent estimate is "highly biased" when features are dependent. The paper proposes more accurate conditional estimators that exploit tree structure (package `acv00`). Note: the venue is AISTATS, not NeurIPS. — [PMLR](https://proceedings.mlr.press/v151/amoukou22a.html); [arXiv 2106.03820](https://arxiv.org/abs/2106.03820)
- **Caraker, Arnold & Rhoads (2026), "First-Mover Bias in Gradient Boosting Explanations"** **[PP][V]**. The paper uses interventional TreeSHAP with a 100-sample background and itself notes this may be insufficient for high-dimensional, strongly correlated data. — [arXiv 2603.22346](https://arxiv.org/abs/2603.22346)

### Inferences
- **Novelty of "reference-set optimization":**
  - **Optimizing the background for faithfulness or contrastiveness:** partial prior art exists (CoSHAP, local/similar backgrounds, InstanceSHAP).
  - **Optimizing the background adversarially:** this exists too (Fool SHAP).
  - **Optimizing for stability across retraining seeds:** I found no paper. This is plausibly novel, but it needs careful framing: Fool SHAP shows that selecting a background can manufacture conclusions, so any "optimized" background must be constrained to stay distributionally faithful (for example, check it with the same kind of detection tests Fool SHAP evades).
- **Mismatch with the thesis's instability mechanism:** the thesis instability (redundancy between engineered features and their source columns) is a model-side, credit-allocation problem. Changing the background alone cannot make a model that splits on `card1` attribute credit to `card1_freq`. Under interventional SHAP the background mainly rescales contributions. Reference-set optimization is therefore unlikely to fix within-group rank flips. This matches the Caraker et al. finding (Q2) that interventional SHAP and marginal SHAP flip at the same boundary.
- **Low-cost confound control for the follow-up:** switching from path-dependent to interventional TreeSHAP with one fixed background shared across all 30 seeds removes one source of seed-to-seed variance (the per-model cover-based reference). It is worth reporting as a control.

### Gaps / unverified (recalled, not re-fetched in this session; confirm before citing)
- **Janzing, Minorics & Blöbaum (2020), "Feature relevance quantification in explainable AI: A causal problem"**, AISTATS 2020, PMLR 108 (likely https://proceedings.mlr.press/v108/janzing20a.html). Argues interventional (marginal) rather than observational (conditional) expectations are the correct choice.
- **Chen, Janizek, Lundberg & Lee (2020), "True to the Model or True to the Data?"**, arXiv 2006.16234 (ICML 2020 WHI workshop). Interventional = true to the model, observational = true to the data. Likely workshop only, so treat as **[PP]**.
- **Lundberg et al. (2020), "From local explanations to global understanding with explainable AI for trees"**, Nature Machine Intelligence 2:56–67 (arXiv 1905.04610). Introduces interventional vs path-dependent TreeSHAP.
- **Sturmfels, Lundberg & Lee (2020), "Visualizing the Impact of Feature Attribution Baselines"**, Distill (doi 10.23915/distill.00022).
- **Merrick & Taly (2020), "The Explanation Game: Explaining ML models using Shapley values"**, CD-MAKE 2020 (arXiv 1909.08128). Uses reference distributions and confidence intervals.
- **Ghalebikesabi et al. (2021), "On Locality of Local Explanation Models"**, NeurIPS 2021. Neighbourhood reference distributions.
- **Covert, Lundberg & Lee (2021), "Explaining by Removing: A Unified Framework for Model Explanation"**, JMLR 22.
- I found no study that quantifies background-size effects specifically for **interventional TreeSHAP on GBDTs**. The size studies cover deep learning or are informal.

---

## Q2. Correlated/redundant features: dependence-aware, grouped, causal and asymmetric Shapley values; impossibility results; how GBDT split selection allocates credit

### Takeaway
There is a mature literature on making Shapley values dependence-aware (conditional, on-manifold, causal, asymmetric) and on grouping features (groupShapley, shapr). In 2026, preprints by Caraker, Arnold & Rhoads formalized the effect the thesis observed. Within a collinear group, a single GBDT's ranking is close to a coin flip across seeds, and switching to conditional or interventional SHAP does not fix this when the features have equal effect. The fix they propose is to aggregate over independently trained models (DASH) and report group totals. Neither 2026 paper is peer-reviewed yet.

### Cited Findings
**Impossibility and first-mover results (directly relevant, preprints)**
- **Caraker, Arnold & Rhoads, "First-Mover Bias in Gradient Boosting Explanations: Mechanism, Detection, and Resolution"**, arXiv 2603.22346 **[PP][V]**.
  - **Versions:** v1 22 Mar 2026; v2 6 Apr 2026. Comment: "Major revision for TMLR" (no acceptance shown).
  - **Mechanism:** "first-mover bias" is path-dependent concentration of SHAP importance caused by sequential residual fitting under multicollinearity.
  - **Method and diagnostics:** proposes DASH (Diversified Aggregation of SHAP), a Feature Stability Index, and an Importance-Stability Plot.
  - **Results:** a single large model with the same total tree count is the *least* reproducible option. DASH and seed-averaging ("Stochastic Retrain") restore stability (about 0.977 vs 0.958 Single Best at ρ=0.9). On the Breast Cancer data, DASH raises stability from 0.376 to 0.925.
  — [arXiv abs](https://arxiv.org/abs/2603.22346)
- **Caraker, Arnold & Rhoads, "The Attribution Impossibility: No Feature Ranking Is Faithful, Stable, and Complete Under Collinearity"**, arXiv 2605.21492 **[PP][V]**.
  - **Authors:** same authors, listed as independent researchers.
  - **Date:** v1 is shown as 8 Apr 2026. *Inconsistency:* the 2605 identifier normally means a May 2026 submission, so treat the date with caution. Comment: "66 pages, 12 figures, 305 Lean 4 theorems". No venue.
  - **Definitions:** faithful = the ranking follows the model's attributions; stable = one fixed relation applied identically to all models; complete = every pair of features is decided.
  - **Theorem:** no ranking satisfies all three under collinearity. Faithful-complete methods flip up to 50% of the time across seeds, and ensemble methods are stable but report ties within symmetric groups.
  - **Attribution ratio:** for GBDT the ratio grows as 1/(1−ρ²). This form is Lean-verified. The authors give 1/(1−αρ²), with α the per-tree signal fraction, as an empirical correction.
  - **Empirical survey:** 68% of 77 public datasets show instability.
  - **Conditional SHAP (§8.1):** it does not escape the theorem when causal effects are equal, and at ρ=0.9 marginal and interventional SHAP stop flipping at the same effect gap (Δβ≈0.20).
  - **Recommendations (§9.4):** report each correlated group's total DASH attribution and state the within-group flip rate. Within-group features are "interchangeable". A consensus of M ≥ 25 models brings flips below 1%.
  - **Limitations (self-stated):** a train/test-split confound (about 63% of instability is model-level), and the proportionality axiom being violated for deep trees.
  — [arXiv abs](https://arxiv.org/abs/2605.21492); [HTML](https://arxiv.org/html/2605.21492)

**Dependence-aware, causal and asymmetric Shapley**
- **Heskes, Sijben, Bucur & Claassen, "Causal Shapley Values: Exploiting causal knowledge to explain individual predictions of complex models"**, NeurIPS 2020 **[PR][V]**. Uses do-calculus to give total-effect attributions that split direct and indirect effects, as distinct from marginal and conditional values. — [arXiv 2011.01625](https://arxiv.org/abs/2011.01625)
- **Frye, Rowat & Feige, "Asymmetric Shapley values: incorporating causal knowledge into model-agnostic explainability"**, NeurIPS 2020 **[PR][V]**. Relaxes the symmetry axiom and restricts feature orderings using partial causal knowledge, without needing a full causal graph. This is relevant here because an engineered feature such as `card1_freq` is a deterministic descendant of `card1`, so asymmetric or causal Shapley values could assign credit to the source feature by design. — [NeurIPS page](https://papers.nips.cc/paper/2020/hash/0d770c496aa3da6d2c3f2bd19e7b9d6b-Abstract.html); [arXiv 1910.06358](https://arxiv.org/abs/1910.06358)
- **Frye, de Mijolla, Begley, Cowton, Stanley & Feige, "Shapley explainability on the data manifold"** **[V on arXiv; ICLR 2021 per prior knowledge]**. On-manifold (conditional) Shapley values for correlated data. — [arXiv 2006.01272](https://arxiv.org/abs/2006.01272)

**Grouping**
- **Jullum, Redelmeier & Aas, "groupShapley: Efficient prediction explanation with Shapley values for feature groups"** (2021) **[PP on arXiv; also XAI.it 2021 workshop (CEUR-WS Vol-3014) and NR technical note SAMBA/20/21][V]**.
  - **Method:** computes Shapley values for predefined groups of features (grouped by type or dependence).
  - **Relation to per-feature values:** under certain conditions this equals summing the per-feature Shapley values within each group, and the paper's simulations show where the two differ.
  - **Motivation:** computational cost and interpretability, *not* retraining stability.
  - **Implementation:** the R package `shapr` exposes a `group` argument.
  — [arXiv 2106.12228](https://arxiv.org/abs/2106.12228); [CEUR-WS paper](https://ceur-ws.org/Vol-3014/paper3.pdf); [shapr vignette](https://archive.linux.duke.edu/cran/web/packages/shapr/vignettes/general_usage.html)
- **Group Shapley for business/economic data with significance testing** (arXiv 2501.03041, 2025) **[PP][V via search only]**. — [arXiv 2501.03041](https://arxiv.org/abs/2501.03041)
- **GRASP: GRoup-shApley feature Selection for Patients** (arXiv 2602.11084, 2026) **[PP][V via search only]**. Lets correlated features enter or leave feature selection together, which the authors report improves *selection* stability. This is not seed-retraining SHAP stability. — [arXiv 2602.11084](https://arxiv.org/abs/2602.11084)

**GBDT split selection and column subsampling**
- **Caraker et al. (2603.22346) [PP]:** at each split a boosted tree must pick one feature from a correlated set, and later trees fit the residual, so the first mover accumulates credit. Seed-dependent randomness (row and column subsampling) decides which feature moves first, hence seed-to-seed flips. Restricting columns per tree spreads usage across the group. — [arXiv 2603.22346](https://arxiv.org/abs/2603.22346)
- **Informal evidence (blog, not peer-reviewed)** on XGBoost with a duplicated feature:
  - with `colsample_bytree=1.0` the first copy consistently takes all the splits and SHAP credit;
  - with small values (0.3) credit is diluted across both copies, and both can look unimportant.
  — [Medium: SHAP value dilution](https://medium.com/@xwang222/shap-value-dilution-how-xgboost-feature-sampling-misleads-0a20eed2e6c8)
- **Amoukou et al. (AISTATS 2022) [PR]:** path-dependent TreeSHAP is biased under feature dependence (see Q1). — [PMLR](https://proceedings.mlr.press/v151/amoukou22a.html)

### Inferences
- **The thesis finding is already formalized.** Instability of top-5 SHAP driven by engineered-feature/source redundancy (card1 vs card1 frequency encoding; TransactionAmt vs per-user mean amount) is, as of Dec 2026, a recognized phenomenon. Caraker et al. formalize it, but only in unreviewed preprints. The thesis can cite them as concurrent or independent confirmation on a real, large fraud dataset (IEEE-CIS). The engineered-vs-source angle, where the redundancy is created by the analyst's own feature engineering, is a distinctive framing they do not appear to emphasize. I did not see it in the portions I read.
- **"Correlated-feature grouping" alone is not novel:** groupShapley, shapr groups, and Caraker et al.'s "report group totals" recommendation already cover it. What could still be novel:
  - (a) an empirical benchmark of *group-level* vs *feature-level* top-k stability across many retraining seeds on a large real-world fraud dataset;
  - (b) grouping defined by *feature-engineering lineage* (source column + derived encodings) rather than by correlation clustering;
  - (c) comparing grouping (a post-hoc fix) with DASH/seed-averaging (an ensemble fix) and with asymmetric or causal Shapley that use the known derivation graph.
- **Causal/asymmetric Shapley is an under-explored fit.** Derived features have a known, deterministic causal parent, which is exactly the partial causal knowledge asymmetric Shapley needs. I found no paper applying it to stabilize attributions of engineered features.
- **Conditional or interventional SHAP is not expected to fix the instability.** Caraker et al. §8.1 show this for equal-effect collinear pairs.

### Gaps / unverified (not re-fetched in this session)
- **Aas, Jullum & Løland (2021), "Explaining individual predictions when features are dependent: More accurate approximations to Shapley values"**, Artificial Intelligence 298:103502 (arXiv 1903.10464). It is very likely correct and is cited by Heskes et al., but the publisher page was not fetched.
- **Covert, Lundberg & Lee (2020), "Understanding Global Feature Contributions With Additive Importance Measures" (SAGE)**, NeurIPS 2020. Supports feature groups.
- **Au, Herbinger, Stachl, Bischl & Casalicchio (2022), "Grouped feature importance and combined features effect plot"**, Data Mining and Knowledge Discovery (arXiv 2104.11688).
- **Bilodeau, Jaques, Koh & Kim (2024), "Impossibility theorems for feature attribution"**, PNAS. It is cited by Caraker et al. but was not fetched. Note that it is a different impossibility, about inferring model behaviour, not seed stability.
- **Filom, Miroshnikov, Kotsiopoulos & Kannan, "On marginal feature attributions of tree-based models"** (arXiv 2302.08434). Seen in search results only, and the exact author list was not confirmed.
- I found no peer-reviewed controlled study that isolates the effect of `colsample_bytree` / LightGBM `feature_fraction` on SHAP credit allocation among redundant features. The evidence is the Caraker preprint plus blogs.
- The related-work section of 2605.21492 was not retrievable through the fetch tool, so I could not check whether it discusses groupShapley, SAGE, or column subsampling.

---

## Q3. Is there work combining grouping of redundant features with stability across retraining?

### Takeaway
Only partly, and only in preprints. Caraker, Arnold & Rhoads (2026) combine multi-seed instability, collinear groups, ensemble aggregation (DASH), and a recommendation to report group-level totals with flip rates. I found no peer-reviewed paper that benchmarks group-level SHAP stability across retraining seeds, and none that defines groups by feature-engineering lineage.

### Cited Findings
- **2605.21492 §9.4 [PP]:** report each correlated group's total DASH attribution and its share of the prediction, plus the estimated within-group flip rate. Group totals are stable, and within-group features should be treated as interchangeable. — [arXiv HTML](https://arxiv.org/html/2605.21492)
- **2603.22346 [PP]:** DASH and seed-averaging restore stability under collinearity. The paper provides diagnostics (FSI, Importance-Stability Plot) that work without ground-truth importances. — [arXiv](https://arxiv.org/abs/2603.22346)
- **groupShapley [PP / workshop]:** groups are motivated by computation and interpretability, not by retraining stability. — [arXiv 2106.12228](https://arxiv.org/abs/2106.12228)
- **GRASP [PP]:** group-wise selection is reported to improve *feature-selection* stability, not attribution stability across seeds. — [arXiv 2602.11084](https://arxiv.org/abs/2602.11084)
- **A 2026 chronological fraud/forecasting-style study [PP]** measures seed-to-seed global-importance agreement with Kendall's W (XGBoost lower than LSTM, W=0.951) but does not analyse correlated groups. — [arXiv 2604.14232](https://arxiv.org/abs/2604.14232) (seen via search only; title fragment: "When Does Shapley-Guided Ensembling Help? A Leakage-Controlled Chronological …")

### Inferences
- **Positioning for the follow-up project:**
  - Cite Caraker et al. as the closest prior art. They are unreviewed, and their TMLR submission is under major revision as of Apr 2026, so check its status again before submission.
  - Differentiate along three axes:
    - (1) a large, real, heavily engineered fraud dataset (IEEE-CIS) with 30 seeds;
    - (2) lineage-based grouping of engineered features vs correlation-based grouping;
    - (3) a head-to-head comparison of group-total reporting, DASH/seed-averaging, asymmetric or causal Shapley using the known derivation DAG, and interventional TreeSHAP with a fixed shared background.
- **Reference-set optimization should be a secondary or negative-control arm,** not the main stabilization claim. Both the theory (credit allocation is a model-side problem) and Caraker §8.1 suggest it will not resolve within-group flips. Fool SHAP also shows it risks manipulation.

### Gaps
- I could not confirm whether either Caraker et al. paper has been accepted anywhere as of Dec 2026. I saw only the arXiv listings (v2 of 2603.22346, dated Apr 2026, says "Major revision for TMLR").
- The 2605.21492 submission date (8 Apr 2026 shown) does not match the 2605 identifier. Resolve this by checking the arXiv listing's submission history before citing a date.
- I did not exhaustively search ACM/IEEE venues (e.g. KDD, FAccT 2025–26) for group-level SHAP stability papers. The absence claim rests on general web and arXiv searches.
