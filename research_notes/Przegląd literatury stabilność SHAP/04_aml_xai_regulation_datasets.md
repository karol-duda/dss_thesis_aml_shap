# XAI in AML / Fraud Detection: Literature, Regulatory Context, and Public Datasets for a SHAP-Stability Study

Status as of 2026-12-03. Labels: **[PR]** = peer-reviewed, **[PP]** = preprint / not peer-reviewed, **[REG]** = regulatory / supervisory text, **[SEC]** = secondary source (vendor, law-firm, blog). Items marked **(prior knowledge, not re-fetched this session)** are standard references I know well. They were not opened during this research pass, so check them before citing.

---

## Q1. Which papers apply SHAP/XAI to AML or fraud detection, and do any study explanation stability/consistency there?

### Takeaway
Many papers apply SHAP or LIME to AML and fraud models. Almost none treat explanation stability as the research question. The closest is a 2025 Research Square preprint that adds a Spearman top-10 rank-stability check across model seeds. I found no peer-reviewed benchmark that measures how much SHAP rankings move across retrains or perturbations on AML data. That gap is where the follow-up study fits.

### Cited Findings
- **[PP]** "Explainable and fair anti money laundering models using a reproducible SHAP framework for financial institutions" (Research Square preprint rs-7724977, 2025). It uses TreeSHAP for Random Forest and KernelSHAP for an MLP. Its rank-stability check computes Spearman ρ on top-10 feature rankings across model seeds, alongside faithfulness and fairness checks. This is the closest prior work to a SHAP-stability study on AML. — [Research Square PDF](https://www.researchsquare.com/article/rs-7724977/latest.pdf); [ResearchGate](https://www.researchgate.net/publication/397277568_Explainable_and_fair_anti_money_laundering_models_using_a_reproducible_SHAP_framework_for_financial_institutions)
- **[PP]** "SHAP and LIME Explainability in Financial Machine Learning" (Research Square rs-10464976). It says authors often claim SHAP is more stable than LIME, and concludes that practitioners should verify stability themselves. — [Research Square PDF](https://www.researchsquare.com/article/rs-10464976/v1.pdf)
- **[PP]** "Shapley Value-Guided Adaptive Ensemble Learning for Explainable Financial Fraud Detection with U.S. Regulatory Compliance Validation" (arXiv 2604.14231, 2026). It says post-hoc SHAP explanations can be unstable across runs and lack causal guarantees. It also cites an "explainability-imbalance paradox": applying SMOTE before the train/test split distorts SHAP background distributions. This is relevant to the IEEE-CIS methodology. — [arXiv](https://arxiv.org/pdf/2604.14231)
- **[PR, details not fully verified]** "Deep Learning and Explainable Artificial Intelligence Techniques Applied for Detecting Money Laundering – A Critical Review". A ResearchGate entry with this title exists. I believe it is Kute, Pradhan, Shukla & Alamri, *IEEE Access* 2021, but the search result did not confirm authors or venue. — [ResearchGate](https://www.researchgate.net/publication/352145844_Deep_Learning_and_Explainable_Artificial_Intelligence_Techniques_Applied_for_Detecting_Money_Laundering-A_Critical_Review)
- **[PR]** "Explainable artificial intelligence models for detecting suspicious bank transactions", *International Journal of Machine Learning and Cybernetics* (Springer, 2026). It compares SHAP, LIME and other XAI methods on suspicious-transaction detection. — [Springer](https://link.springer.com/article/10.1007/s13042-026-02994-w)
- **[PR]** "Adaptive Real-Time Financial Fraud Detection with Explainable AI Tools", ACM (DOI 10.1145/3794859). — [ACM DL](https://dl.acm.org/doi/10.1145/3794859)
- **[PR, IEEE conference]** "Explainable Ensemble Learning Model for Anti-Money Laundering Using SHAP Interpretations" (IEEE Xplore doc 11292511). — [IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/11292511/)
- **[PP]** "Exploring Explainable AI in the Financial Sector: Perspectives of Banks and Supervisory Authorities" (arXiv 2111.02244). Interview study of banks and supervisors on XAI requirements. It also describes a case where SHAP output was given to the AML investigator. — [arXiv](https://arxiv.org/pdf/2111.02244)
- **[PP]** Recent pipelines that couple attributions with suspicious-activity narratives: "SCAFDS: Edge-Feature Graph Attention for Interbank Fraud Detection with Attribution-Grounded SAR Generation" (arXiv 2605.18913), and "Detection, Attribution, Narration: An End-to-End Pipeline for Explainable Money Mule Identification" (arXiv 2607.17586). If attributions feed SAR text, unstable attributions mean the narrative itself can change between runs. — [arXiv 2605.18913](https://arxiv.org/pdf/2605.18913); [arXiv 2607.17586](https://arxiv.org/html/2607.17586)
- **[Thesis]** Maksym Lapin, Vilnius 2026, on enhancing AML detection. It proposes evaluating SHAP-grounded explanations on temporal stability and faithfulness. — [eLABa PDF](https://gs.elaba.lt/object/elaba:298360115/298360115.pdf)
- **[PP]** "Can I Trust the Explanations? Investigating Explainable Machine Learning Methods for Monotonic Models" (arXiv 2309.13246). A finance-adjacent study of whether explanations can be trusted. — [arXiv](https://arxiv.org/pdf/2309.13246)

### Inferences
- The AML/fraud XAI literature is mostly *application* work: train a model, show SHAP plots. Stability is at best a side check (one Spearman metric over seeds). A systematic study on AML-like data would be a genuine gap filler. Its axes could be seed, bootstrap, temporal retrain, background-set choice, TreeSHAP interventional vs path-dependent, and imbalance-handling order.
- The SMOTE-before-split critique (arXiv 2604.14231) is directly usable as a methodological warning when moving the IEEE-CIS pipeline to AML data.

### Gaps
- I found no peer-reviewed paper whose *primary* contribution is SHAP stability on AML data. The closest items are preprints.
- Kute et al. (2021) authors and venue were not confirmed this session.
- General SHAP-stability literature (e.g., Alvarez-Melis & Jaakkola 2018; Slack et al. 2020) is outside this note's scope. It is presumably covered in the other notes in this folder.

---

## Q2. Regulatory context: why stable and reproducible explanations matter in regulated monitoring

### Takeaway
No regulation says "SHAP must be stable." Several binding or supervisory texts do require explanation, record-keeping, human review and model validation for AML/fraud models, and those requirements imply that explanations must be reproducible.
- **EU AMLR Art. 76(5).** Customers are entitled to an explanation of automated or AI-supported CDD decisions, except suspicious transaction reports under Art. 69. Applies from 10 July 2027.
- **EU AI Act.** It explicitly *excludes* AI systems for detecting financial fraud from the Annex III creditworthiness high-risk category. AML/fraud monitoring is therefore usually *not* high-risk under the AI Act, which weakens the "AI Act requires it" argument.
- **US.** SR 11-7 was superseded on 17 April 2026 by SR 26-2, which also withdrew SR 21-8 (the BSA/AML model risk statement).

### Cited Findings

**EU AI Act – Regulation (EU) 2024/1689 [REG]**
- Annex III, point 5 covers "Access to and enjoyment of essential private services and essential public services and benefits". Point 5(b) lists "AI systems intended to be used to evaluate the creditworthiness of natural persons or establish their credit score, with the exception of AI systems used for the purpose of detecting financial fraud". — [artificialintelligenceact.eu, Annex III](https://artificialintelligenceact.eu/annex/3/); official text: [EUR-Lex 32024R1689](https://eur-lex.europa.eu/eli/reg/2024/1689/oj)
- The Annex III fetch found no other mention of financial fraud or AML. AML transaction monitoring is not itself an Annex III category. — [artificialintelligenceact.eu, Annex III](https://artificialintelligenceact.eu/annex/3/)
- **(prior knowledge, not re-fetched this session)** These AI Act articles apply only to high-risk systems:
  - Art. 12, record-keeping and automatic logging.
  - Art. 13, transparency and information to deployers, including enabling deployers to "interpret a system's output".
  - Art. 14, human oversight.
  - Art. 86, right to explanation of individual decision-making by deployers of Annex III high-risk systems.

  Recital 58 states that AI systems provided for by Union law for detecting fraud in financial services, and used by financial institutions for prudential purposes, should not be considered high-risk under the creditworthiness point. Check the exact wording on EUR-Lex before quoting.

**EU AMLR – Regulation (EU) 2024/1624 [REG]**
- Art. 76(5) lets obliged entities take decisions based on automated processes, including profiling, or on processes involving AI systems, under three conditions:
  - (a) the data processed is limited to data obtained under Chapter III;
  - (b) decisions to enter into, refuse or maintain a business relationship or occasional transaction, or to increase or decrease CDD under Art. 20, require "meaningful human intervention to ensure the accuracy and appropriateness of such a decision";
  - (c) the customer can obtain an explanation of the decision and challenge it, except in relation to a report under Art. 69 (suspicious transaction reporting).
  — [headlesslaw.com AMLR Art. 76](https://www.headlesslaw.com/amlr/articles/76); full OJ text mirrored at [FIAU Malta PDF](https://fiaumalta.org/app/uploads/2025/02/The-AMLCFT-Regulation-AMLR.pdf)
- Art. 76 applies from 10 July 2027. — [headlesslaw.com](https://www.headlesslaw.com/amlr/articles/76); [SEC] [Myriad AI commentary](https://myriad.ai/resources/human-in-the-loop-eu-aml-regulation-automated-data-processing)
- The AMLR recitals link this to GDPR Art. 22 automated decision-making. — [SEC] [Myriad AI](https://myriad.ai/resources/human-in-the-loop-eu-aml-regulation-automated-data-processing)
- Note for Poland: the AMLR is a directly applicable EU regulation, so it applies in Poland without transposition. The Polish AML Act (ustawa z 1 marca 2018 r.) will need adapting. I did not research Polish implementation details.

**US – SR 11-7 → SR 26-2 [REG]**
- The Federal Reserve, OCC and FDIC issued SR 26-2, "Revised Guidance on Model Risk Management", on 17 April 2026, signed by Randall D. Guynn. It supersedes:
  - SR 11-7, "Guidance on Model Risk Management" (4 April 2011);
  - SR 21-8, the interagency statement on model risk management for BSA/AML bank systems (9 April 2021).

  The revised guidance is "expected to be most relevant to banking organizations with over $30 billion in total assets", and it is risk-based and tailored to each firm's model risk profile. — [federalreserve.gov SR 26-2](https://www.federalreserve.gov/supervisionreg/srletters/SR2602.htm)
- [SEC, unverified against primary] The OCC issued a parallel bulletin (reported as OCC Bulletin 2026-13), withdrawing OCC 2011-12 and OCC 2021-19 (BSA/AML model risk). Secondary sources also say generative and agentic AI are outside the new guidance's scope, with a separate RFI on AI to follow. — [risktemplate.com](https://risktemplate.com/blog/2026-05-02-occ-fed-fdic-revised-model-risk-management-guidance-2026/); [elevateconsult.com](https://elevateconsult.com/insights/sr-11-7-rescinded-model-risk-guidance-ai-gap/)
- SR 11-7 remains the historical reference and is widely cited in XAI papers, but it is no longer current guidance. Original: [federalreserve.gov SR 11-7](https://www.federalreserve.gov/supervisionreg/srletters/sr1107.htm) (prior knowledge URL).

**UK – PRA SS1/23 [REG]**
- "Model risk management principles for banks", a Bank of England / PRA supervisory statement published with PS6/23. It sets out 5 principles and 23 sub-principles. For model tiering, firms should consider measures of a model's interpretability, explainability and transparency, and the potential for designer or data bias. It initially applies to UK-incorporated banks, building societies and PRA-designated investment firms with internal-model approval. — [Bank of England SS1/23 PDF](https://www.bankofengland.co.uk/-/media/boe/files/prudential-regulation/supervisory-statement/2023/ss123.pdf); [SEC] [Solytics summary](https://www.solytics-partners.com/resources/blogs/pra-ss-1-23-model-risk-management)
- Effective date 17 May 2024 (prior knowledge; not confirmed this session).

**EBA [REG]**
- EBA "Follow-up report on machine learning for IRB models" (EBA/REP/2023/28), published 4 August 2023. It follows the November 2021 discussion paper, and covers explainability of complex ML techniques and the interaction with GDPR and the AI Act. — [EBA press release](https://www.eba.europa.eu/eba-publishes-follow-report-use-machine-learning-internal-ratings-based-models); [PDF mirror](https://www.dirittobancario.it/wp-content/uploads/2023/08/Follow-up-report-on-machine-learning-for-IRB-models.pdf)
- No EBA guideline dedicated to ML in AML was found. Related EBA output:
  - **2025 ML/TF risk Opinion.** It notes criminal use of AI and calls for responsible AI deployment with robust governance. — [SEC] [fintech.global](https://fintech.global/2025/08/04/eba-70-flag-high-aml-risk-in-fintech-in-2025/); [EBA Opinion EBA/Op/2025/10 mirror](https://www.dirittobancario.it/wp-content/uploads/2025/07/Parere-EBA-28-luglio-2025-EBA_Op_2025_10.pdf)
  - **Press release on careless use of compliance RegTech.** EuReCA data showed that over half of serious compliance failures reported involved improper use of RegTech tools, including AI. — [EBA press release](https://www.eba.europa.eu/publications-and-media/press-releases/careless-use-innovative-compliance-products-can-lead-money-laundering-and-terrorism-financing-risks)
  - **2025 AML/CFT SupTech report.** — [EBA press release](https://eba.europa.eu/publications-and-media/press-releases/suptech-can-make-anti-money-laundering-and-countering-financing-terrorism-supervision-more-effective)

**FATF [REG – guidance, non-binding]**
- "Opportunities and Challenges of New Technologies for AML/CFT" (July 2021). It identifies technology-based solutions and the obstacles to implementing them. — [FATF](https://fatf-gafi.org/en/publications/Digitaltransformation/Opportunities-challenges-new-technologies-for-aml-cft.html)
- [SEC] Kroll summarises the report's position: supervisors need to understand the AI models, and financial institutions remain responsible for the technical details before deployment. — [Kroll](https://www.kroll.com/en/publications/financial-compliance-regulation/fatf-new-technologies-aml-cft)

### Inferences
- **Strongest legal hook for explanation reproducibility in EU AML: AMLR Art. 76(5)(b)–(c).** The reasoning:
  1. If a customer can obtain an explanation of a CDD decision and challenge it, the institution must be able to regenerate the same explanation later.
  2. An explanation that changes with the random seed or retrain is hard to defend in that challenge.
  3. "Meaningful human intervention" presumes the reviewer sees a reliable rationale.
- **Be careful with the AI Act argument.** Fraud detection is carved out of Annex III 5(b), and AML monitoring is not listed. AI Act Arts. 12, 13 and 86 therefore usually do *not* apply directly to AML/fraud models. They can be cited as a normative benchmark, and as applying if the same model also feeds creditworthiness decisions, but not as a direct obligation.
- **US framing changed in 2026.** Cite SR 26-2 as the current text and SR 11-7 as the historical basis of "effective challenge" and validation. The withdrawal of SR 21-8 (BSA/AML model risk) is notable.

### Gaps
- AI Act Arts. 12, 13, 14, 86 and Recital 58 were not fetched from EUR-Lex in this session (EUR-Lex was not tried because of the tool budget). Their wording needs verification before quoting.
- The SR 26-2 attachment (SR2602a1.pdf) was not read. Whether it mentions explainability or AI was not verified.
- The OCC Bulletin 2026-13 number and the AI scope carve-out are from secondary sources only.
- FATF 2021 explainability wording is from a secondary summary; it was not checked against the PDF.
- No EBA guideline specific to ML in AML was found. If one exists, it was not surfaced. AMLA (the new EU AML authority) RTS/guidelines on AI were not searched.
- Polish implementation (GIIF, KNF statements on AI in AML) was not researched.

---

## Q3. Public datasets for a SHAP-stability study on AML / AML-like data

### Takeaway
For a tabular tree-model + TreeSHAP study, the best candidates are:
- **IBM AMLworld (Altman et al., NeurIPS 2023 D&B)** – CDLA-Sharing-1.0, transaction-level labels, HI/LI × S/M/L variants that allow controlled replication;
- **SAML-D (Oztas et al. 2023)** – 9.5M transactions, 28 typologies;
- **SynthAML (Jensen et al. 2023, *Scientific Data*)** – CC BY 4.0, derived from real Spar Nord bank alerts; alert-level labels.

Elliptic, Elliptic++ and Elliptic2 are Bitcoin graph datasets. Elliptic and Elliptic++ have tabular node features usable with GBDTs; Elliptic2 is subgraph classification and poorly suited to TreeSHAP. 2025–2026 newcomers (AMLNet, CHASE-AML, TransXion, Tide) are mostly preprints.

### Dataset comparison table

| Name | Provider / authors | Domain | Size | Label type | Synthetic / real | Licence | Access URL | Known issues | Suitability for tabular tree + SHAP |
|---|---|---|---|---|---|---|---|---|---|
| **IBM AMLworld** ("IBM Transactions for AML") | Altman, Blanuša, von Niederhäusern, Egressy, Anghel, Atasu (IBM Research); NeurIPS 2023 D&B **[PR]** | Bank transfers (multi-currency, multi-payment-format) | HI/LI × Small/Medium/Large; Large ≈ 175M–180M transactions | Transaction-level binary laundering label ("perfect ground truth"); laundering patterns (fan-in/out, cycles, etc.) | Synthetic (agent-based, calibrated) | CDLA-Sharing-1.0 (per Kaggle page) | [Kaggle](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml); [NeurIPS paper](https://proceedings.neurips.cc/paper_files/paper/2023/file/5f38404edff6f3f642d6fa5892479c42-Paper-Datasets_and_Benchmarks.pdf); [arXiv 2306.16424](https://arxiv.org/abs/2306.16424) | Raw schema is thin (timestamp, banks, accounts, amounts, currencies, format), so feature engineering is needed, typically account/graph aggregates. Benchmarked mainly with GNNs (Multi-GNN). Extreme imbalance. The proceedings PDF cites a Kaggle URL under a different user (maryam1212) than ealtman2019, so confirm which is canonical | **High.** Transaction labels, multiple sizes/illicit ratios for robustness tests, permissive licence. Small variants fit on a laptop |
| **SAML-D** | Oztas, Cetinkaya, Adedoyin, Budka, Dogan, Aksu; IEEE ICEBE 2023, pp. 47–54, DOI 10.1109/ICEBE59045.2023.00028 **[PR, conference]** | Bank transaction monitoring (UK-oriented, cross-border, payment types) | 9,504,852 transactions; 0.1039% suspicious | Transaction-level binary + typology (28: 11 normal, 17 suspicious) | Synthetic (typology generator informed by literature and AML specialist interviews) | CC BY-NC-SA 4.0 (third-party report; verify on Kaggle) | [Kaggle](https://www.kaggle.com/datasets/berkanoztas/synthetic-transaction-monitoring-dataset-aml); [paper PDF](https://eprints.bournemouth.ac.uk/40982/1/Full_IEEE_Dataset_Conference_Paper%20(4).pdf); [GitHub README](https://github.com/BOztasUK/Anti_Money_Laundering_Transaction_Data_SAML-D) | Only 12 features. Typology label can leak if used as a feature. Authors say typologies cannot cover all laundering strategies. Non-commercial licence | **High.** Native tabular, transaction labels, typology labels allow "does SHAP stay stable within typology" analysis |
| **SynthAML** | Jensen, Ferwerda, Jørgensen, Jensen, Borg, Krogh, Jensen, Iosifidis; *Scientific Data* 10:661 (2023), DOI 10.1038/s41597-023-02569-2 **[PR]** | Bank AML alerts (Spar Nord, Denmark) | ~20,000 alerts; >16M transactions | Alert-level outcome (reported / not); ~17% reported | Synthetic, generated from real bank data | CC BY 4.0 | [PMC article](https://pmc.ncbi.nlm.nih.gov/articles/PMC10539331/); figshare DOI 10.6084/m9.figshare.c.6504421.v1 | Dates only quarter-accurate. Only investigated alerts (selection bias). 17% positive rate far above real-world rates. Synthetic→real transfer gap (LightGBM AUC 63.09 vs 75.55). Some distribution distortions. Generation code not shared | **Medium-high.** Closest to a real alert-triage setting. Needs aggregation from transactions to alert-level features, and has a small number of labelled units |
| **AMLSim** | IBM (GitHub IBM/AMLSim) | Simulator for bank transfer graphs | Configurable | Account/transaction SAR flags | Synthetic generator | Apache-2.0 (prior knowledge, not re-verified) | github.com/IBM/AMLSim (prior knowledge) | Generator rather than fixed benchmark; older; superseded by AMLworld | **Medium.** Useful for controlled experiments but needs a generation pipeline |
| **Elliptic** | Weber et al. 2019 (Elliptic, MIT-IBM, KDD Anomaly Detection in Finance workshop) | Bitcoin transactions | 203,769 tx nodes, ~234k edges, 166 features; ~2% illicit, ~21% licit, rest unknown (prior knowledge, not re-verified) | Node (transaction) label: illicit / licit / unknown | Real (anonymised) | Kaggle listing; licence not verified | kaggle.com/ellipticco/elliptic-data-set (prior knowledge) | Features anonymised, so SHAP is hard to interpret. Known temporal "dark market shutdown" shift after time step 43. Crypto rather than bank AML | **Medium.** Tabular node features work with GBDT + TreeSHAP and give a temporal-stability test, but explanations are not semantically meaningful |
| **Elliptic++** | Elmougy & Liu, KDD 2023, DOI 10.1145/3580305.3599803 **[PR]**; arXiv 2306.06108 | Bitcoin transactions + wallets | Extends Elliptic; >822k wallet addresses, 56 features per wallet node, 1.27M temporal interactions | Transaction and wallet illicit/licit/unknown | Real | Not verified (GitHub repo) | [arXiv](https://arxiv.org/abs/2306.06108); [GitHub](http://github.com/git-disl/EllipticPlusPlus) | Same anonymisation issue for transaction features. Wallet features are more interpretable | **Medium** |
| **Elliptic2** | Bellei, Xu, Phillips, Robinson, Weber, Kaler, Leiserson, Arvind, Chen; arXiv 2404.19109 (KDD MLF Workshop 2024) **[PP/workshop]** | Bitcoin cluster graph | 122K labelled subgraphs; background graph 49M node clusters, 196M edges | Subgraph-level (illicit-linked or not) | Real | Paper CC BY 4.0; dataset licence not stated | [arXiv](https://arxiv.org/abs/2404.19109); [elliptic.co/elliptic2](http://elliptic.co/elliptic2); [GitHub](https://github.com/MITIBMxGraph/Elliptic2) | Graph-native task, very large | **Low** for TreeSHAP; graph explainers are needed |
| **PaySim** | Lopez-Rojas, Elmir, Axelsson, EMSS 2016 (prior knowledge, not re-verified) | Mobile money (fraud, not AML) | ~6.36M transactions (Kaggle version, prior knowledge) | Transaction fraud flag | Synthetic (from an African mobile-money provider's logs) | Kaggle CC BY-SA 4.0 (prior knowledge; verify) | kaggle.com/datasets/ealaxi/paysim1 (prior knowledge) | Known leakage via balance columns. Fraud, not AML | **Medium-low.** Easy tabular, but leakage problems and off-domain |
| **IEEE-CIS Fraud Detection** | Vesta Corp. / IEEE CIS, Kaggle competition 2019 (prior knowledge) | Card-not-present payment fraud | ~590k train transactions, ~430+ features (prior knowledge) | Transaction fraud flag | Real (anonymised) | Kaggle competition rules (restrictive) | kaggle.com/c/ieee-fraud-detection (prior knowledge) | Anonymised features; payment fraud, not AML (the MSc baseline) | Baseline used in the MSc; good tabular SHAP test bed but not AML |
| **AMLNet** (2025) | arXiv 2509.11595 **[PP]** | Multi-agent synthetic bank transactions | ~1.09M transactions; ~0.16% laundering (v2.0: ~1,411 suspicious, ~0.13%) | Transaction-level laundering (+ fraud in v2.0) | Synthetic (LLM / knowledge-based multi-agent) | CC BY-NC 4.0 (per search summary) | [arXiv](https://arxiv.org/pdf/2509.11595); [Zenodo v2.0](https://zenodo.org/records/21237971) | Preprint; new; little external validation | **Medium.** Tabular, but small positive count makes stability estimates noisy |
| **CHASE-AML** (2026) | Zenodo record (authors not verified) | Synthetic banking | ~33M settled transactions, 500k accounts, 26 suspicious typologies, ~3.4 GB | Transaction / case-level typology labels | Synthetic | Not verified | [Zenodo](https://zenodo.org/records/24242392) | No generator code; not peer-reviewed | Potentially high; unverified |
| **TransXion** (2026) | arXiv 2604.17420 **[PP]** | Graph benchmark with entity profiles | ~3M transactions, 50k entities, ~0.15% laundering | Transaction laundering | Synthetic | Not verified | [arXiv](https://arxiv.org/html/2604.17420v2) | Graph-oriented | Medium (profiles can be tabularised) |
| **Tide** (2026) | arXiv 2603.01863 **[PP]** | Customisable AML dataset generator | n/a | n/a | Synthetic generator | Not verified | [arXiv](https://arxiv.org/pdf/2603.01863) | Contents not read | Unknown |
| Turing / FCA synthetic AML data | Alan Turing Institute with the FCA | Bank transactions | Not confirmed | — | Synthetic | — | [Turing project page](https://www.turing.ac.uk/research/research-projects/synthetic-data-anti-money-laundering) | Release via FCA Digital Sandbox not confirmed public | Unknown; access probably restricted |

### Cited Findings
- AMLworld / IBM:
  - NeurIPS 2023 D&B paper with HI and LI groups, each in small, medium and large sizes; large has 175M–180M transactions. The datasets are on Kaggle under a Community Data License Agreement. — [NeurIPS proceedings PDF](https://proceedings.neurips.cc/paper_files/paper/2023/file/5f38404edff6f3f642d6fa5892479c42-Paper-Datasets_and_Benchmarks.pdf)
  - The Kaggle page lists CDLA-Sharing-1.0. — [Kaggle](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml)
  - arXiv v1 22 Jun 2023, v3 25 Jan 2024; six authors as listed in the table. — [arXiv](https://arxiv.org/abs/2306.16424)
- SAML-D: 9,504,852 transactions, 0.1039% suspicious, 12 features, 28 typologies (11 normal / 17 suspicious), 15 graphical network structures; DOI 10.1109/ICEBE59045.2023.00028. — [Bournemouth eprint](https://eprints.bournemouth.ac.uk/40982/1/Full_IEEE_Dataset_Conference_Paper%20(4).pdf); [Kaggle](https://www.kaggle.com/datasets/berkanoztas/synthetic-transaction-monitoring-dataset-aml); Oztas PhD thesis 2024 at [Bournemouth eprints](https://eprints.bournemouth.ac.uk/41326/1/OZTAS,%20Berkan_Ph.D._2024.pdf)
- SynthAML: all details and limitations as in the table. — [PMC10539331](https://pmc.ncbi.nlm.nih.gov/articles/PMC10539331/)
- Elliptic2: 122K labelled subgraphs, 49M node clusters, 196M edges, subgraph classification. — [arXiv 2404.19109](https://arxiv.org/abs/2404.19109)
- Elliptic++: >822k wallet nodes, 56 features, 1.27M temporal interactions, KDD 2023 DOI. — [arXiv 2306.06108](https://arxiv.org/abs/2306.06108)
- AMLNet, CHASE-AML, TransXion, Tide: summary-level data from search results only. — links in table

### Inferences
- **Recommended primary dataset: IBM AMLworld HI-Small and LI-Small.** It is genuinely AML, has transaction-level ground truth and a permissive sharing licence, and its HI vs LI variants give a natural "does explanation stability depend on illicit prevalence" experiment. Tabular features must be engineered, e.g., per-account rolling aggregates and fan-in/fan-out counts.
- **Recommended secondary datasets:**
  - **SAML-D.** Its typology labels allow typology-stratified SHAP stability. The NC licence is fine for academic work.
  - **SynthAML.** It is the only dataset anchored in a real bank's alerts, and the alert-triage framing matches AMLR Art. 76 "decision" semantics. Its quarter-level dates make temporal-retrain stability tests coarse.
- **Elliptic (original)** can serve as a real-data, temporal-drift robustness check. Feature anonymisation limits semantic interpretation of SHAP, but rank-stability metrics remain valid.
- All candidates are public or synthetic, which satisfies the no-confidential-data constraint. Check that CDLA-Sharing and CC BY-NC-SA terms are respected if derived data is redistributed (CDLA-Sharing requires sharing derived data under the same terms).

### Gaps
- Not re-fetched this session, so verify before citing:
  - Elliptic (Weber et al. 2019) exact counts and licence;
  - PaySim citation details and licence;
  - IEEE-CIS details;
  - AMLSim licence.
- SAML-D licence is from a third-party GitHub project; confirm on the Kaggle page.
- The canonical Kaggle URL for AMLworld is ambiguous (ealtman2019 vs maryam1212 cited in the proceedings).
- CHASE-AML authors and licence, Tide contents, and Turing/FCA dataset release status were not verified.
- No dataset was found with *real* bank AML transaction-level labels that is publicly available. This is expected given confidentiality.
