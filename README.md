# Interpretable LLM Features for Czech Cognitive-Impairment Screening

Master's thesis project (Data Science, VŠE Prague) on extracting **interpretable linguistic features with large language models** from transcripts of spontaneous Czech picture descriptions, and testing whether they can screen for cognitive impairment as well as black-box text classifiers.

The data come from the [DigiDiaDem](https://www.digidiadem.cz/) speech-cognitive dataset. Participants describe a complex lake-scene picture, and each transcript is labelled as healthy or cognitively impaired (MCI or mild dementia).

> **Status:** work in progress. Results below are preliminary and are being re-verified as the code is consolidated into a smaller set of notebooks.

---

## Research questions

| # | Question |
|---|----------|
| **RQ1** | Can classical ML models on LLM-generated features match embedding-based classifiers (RoBERTa-family) on standard metrics? |
| **RQ2** | How stable are the extracted features across different LLMs, and how sensitive are they to prompt design? |
| **RQ3** | Can association / action rules mined over the feature space guide controlled data augmentation that improves classification? |
| **RQ4** | Does the approach transfer to English picture descriptions (Cookie Theft)? |

---

## Approach

```
 transcript ──► LLM (label-blind prompt) ──► counts + quoted evidence for 13 linguistic phenomena
                                                    │
                          groundedness check ◄──────┤
                          cross-model stability gate (Spearman ρ ≥ 0.60)
                                                    ▼
                         frozen feature set (13 rate features + 7 surface statistics)
                                                    ▼
                  ElasticNet logistic regression  (+ L2 LR and linear SVM as robustness checks)
                                                    ▼
                  compared against: majority, surface stats, TF-IDF, RoBERTa-family embeddings
```

**Design choices**

- **Counts and evidence, not categories.** The prompt asks the LLM to count and quote instances of phenomena such as hedging, deixis, self-correction, propositional density and entity mentions. An earlier version using coarse categorical levels lost most of the signal.
- **Label-blind extraction.** The prompt never sees diagnosis labels or class descriptions. Feature discovery uses only the unlabelled exploration split.
- **Groundedness.** Every quoted evidence span is checked against the source transcript to detect fabricated evidence (mean groundedness 0.98).
- **Feature gates before modelling.** Features that are degenerate (mostly constant) or unstable across two independent LLMs are dropped mechanically, and the survivors are frozen.
- **Careful evaluation on a small dataset.** Repeated stratified 5-fold CV (10 repeats) and paired bootstrap tests on matched predictions are used throughout. The 61-document test set is opened **once**, after every upstream decision is frozen.
- **Text only.** No demographic variables (age, sex, education) are used as features or references.

---

## Preliminary results

Held-out test set (n = 61), ROC AUC:

| Model | Test AUC |
|-------|---------:|
| TF-IDF character n-grams + logistic regression | 0.867 |
| RobeCzech (fine-tuned) | 0.836 |
| **LLM features (frozen, ElasticNet)** | **0.807** |
| FERNET-C5-RoBERTa (original baseline) | 0.742 |

Key takeaways so far:

- Interpretable LLM features recover most, but not all, of the signal captured by embeddings. In cross-validation they are statistically indistinguishable from the best frozen Czech encoders.
- A surface-lexical TF-IDF model is the strongest Czech baseline. It cannot transfer across languages or pictures, which is where construct-level LLM features may help (RQ4).
- 13 of 16 count-based features are stable across two LLMs at the pre-registered threshold, and all 16 agree on the direction of group differences.
- The custom prompt clearly outperforms the extraction library's built-in default prompt.

With only 61 test documents, bootstrap confidence intervals are wide (roughly 0.2–0.3 AUC), so small differences between models should not be over-interpreted. CV on the training set is the primary evidence.

---

## Repository structure

<!-- TODO: adjust names to match the final notebooks -->

```
.
├── notebooks/
│   ├── 01_data_and_eda.ipynb          # corpus build, splits, descriptive analysis
│   ├── 02_protocol_and_baselines.ipynb# CV protocol, majority / surface / TF-IDF baselines
│   ├── 03_llm_features.ipynb          # prompt, extraction, groundedness, stability gates
│   ├── 04_embeddings.ipynb            # RoBERTa-family embedding classifiers
│   └── 05_final_test.ipynb            # single confirmatory read of the test set
├── src/                               # shared helpers (evaluation, plotting)
├── outputs/                           # cached LLM responses and figures (no raw data)
├── requirements.txt
└── README.md
```

---

## Getting started

### 1. Environment

```bash
git clone https://github.com/AssylbekO/Alzheimer-LLM-features.git
cd Alzheimer-LLM-features
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Data

The transcripts are **not included** in this repository. The raw DigiDiaDem data may not be distributed outside FIS VŠE, and a public release is planned via LINDAT/CLARIN.

To run the notebooks, place the transcripts in the following layout (one `.txt` file per utterance, folder name = label):

```
fileDataset/
├── overview/          # unlabelled exploration split (train.extra)
├── train/{positive,negative}/
└── test/{positive,negative}/
```

Positive = diagnosis code 2 (MCI) or 3 (mild dementia). Negative = code 0.

### 3. LLM endpoint (only needed to re-run extraction)

Extraction uses an OpenAI-compatible endpoint. Set credentials as environment variables and never commit them:

```bash
export LLM_BASE_URL="https://<your-endpoint>/v1"
export LLM_API_KEY="<your-key>"
```

Primary extraction model: `qwen3.5:122b`. Stability check model: `qwen3.6-35b`. Cached LLM responses are stored under `outputs/`, so notebooks can be re-run end to end without calling the endpoint.

### 4. Run order

Execute the notebooks in numerical order. Seeds are fixed, and the test set is only read in `05_final_test.ipynb`.

---

## Roadmap

- [x] Data contract and diagnostic analysis
- [x] Evaluation harness (repeated CV, paired bootstrap, locked test function)
- [x] LLM feature extraction, stability gates and frozen feature set
- [x] Embedding baselines under a matched protocol
- [ ] Association / action rules for controlled augmentation (RQ3)
- [ ] English transfer on Cookie Theft picture descriptions (RQ4)
- [ ] Final write-up and reproducibility package

---

## References

- Šmídl, L. et al. *The DigiDiaDem Speech-Cognitive Dataset: Initial Experiments on Detecting Cognitive Impairments From Speech.* IEEE Access, 2026. [doi / IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/11373370/)
- FERNET-C5-RoBERTa: [`fav-kky/FERNET-C5-RoBERTa`](https://huggingface.co/fav-kky/FERNET-C5-RoBERTa) on Hugging Face

## Acknowledgements

Thesis supervised and advised by Dr. Kliegr and Dr. Vita (FIS VŠE), who provided the proposal, the transcripts and the initial code base.

## Author

**Assylbek** · [GitHub: AssylbekO](https://github.com/AssylbekO)

## License

<!-- TODO: choose a licence (e.g. MIT for code). The data are NOT covered by it. -->
Code: to be specified. The DigiDiaDem data are subject to separate access restrictions.
