# Multimodal CTR Prediction on MicroLens-1M

Solution to the **WWW 2025 EReL@MIR Multimodal CTR Prediction Challenge** (Task 1: multimodal item embedding, Task 2: multimodal CTR prediction), built on the official challenge repository and the FuxiCTR library.

![Graphical abstract](docs/graphical_abstract.png)

## 1. Overview

The challenge is made of two separately trained models, used in cascade:

| Stage | Goal | What we do |
|---|---|---|
| **Task 1** | Build a 128-dimensional embedding for every item from its text and cover image | L2-normalize the BERT (768-d) and CLIP RN50 (1024-d) features, apply one PCA per modality (64 + 64 dimensions) and concatenate |
| **Task 2** | Predict the click probability (pCTR) of a user on a candidate item | Deep Interest Network (DIN, FuxiCTR 2.3.10) trained on user histories and the item embeddings |

The final score on Codabench combines the AUC of both tasks. The whole test set (343,025 rows) is predicted for every submission.

## 2. Data

MicroLens-1M (`MicroLens_1M_x2` version of the challenge):

| File | Rows |
|---|---|
| `train.parquet` | 6,155,540 |
| `valid.parquet` | 340,220 |
| `test_unlabeled.parquet` | 343,025 |
| `item_info.parquet` | 91,718 |
| `item_raw_feature.parquet` | 91,717 |

The data are **not** included in this repository. They are available from the challenge page: <https://erel-mir.github.io/challenge/mmctr-track2/>.

## 3. Method

### Task 1: item embeddings

1. Load `txt_emb_BERT` (768-d) and `img_emb_CLIPRN50` (1024-d) from `item_raw_feature.parquet`.
2. L2-normalize each modality.
3. Separate PCA: BERT 768 to 64, CLIP 1024 to 64 (a joint PCA to 128 is also implemented for comparison).
4. Concatenate to a 128-d vector per item and write it to a new `item_info.parquet`. Row 0 (padding) stays at zero, as required by the rules.

Implementation: `fabriquer_embeddings()` in the notebook.

### Task 2: CTR prediction

Base model: **DIN** (`src/DIN.py`, from the official repository).

1. Feature embedding layer (dimension 32).
2. Target item representation and user history sequence (item embeddings).
3. DIN attention between the target item and each history item, then interest pooling.
4. Concatenation with the other feature embeddings.
5. MLP `[1024, 512, 256]` with dropout, sigmoid output (pCTR).

Metrics: AUC (main) and logloss on the validation split.

### Extension: DCNv2 (implemented, not yet evaluated)

`src/DIN_DCN.py` inserts a DCNv2 cross network (`CrossNetV2` from FuxiCTR) between the concatenated representation and the MLP. This direction comes from the top teams of the same challenge [1, 2]. The cross layer was unit-tested on random tensors; **no validation result is reported yet**, so no conclusion is drawn from it.

## 4. Results

Validation AUC (higher is better), recorded in the notebook logs and in `results/*.csv`.

| Experiment | Item embeddings | Val. AUC | Val. logloss |
|---|---|---|---|
| Reference (official configuration) | official | 0.758987 | 0.429583 |
| Stronger regularization (emb. reg. 1e-5, dropout 0.3, lr 1e-3) | official | 0.760812 | 0.433042 |
| Config 06 | official | 0.756915 | 0.431370 |
| Config 07 (official hyper-parameters) | Task 1 PCA 64 + 64 | 0.771140 (best epoch) | 0.421338 |

Official Codabench score of our first submission (official embeddings, stronger regularization): **AUC 0.7618** on the test set.

Validation AUC and Codabench AUC are different measurements and are never mixed in this table. The Codabench score of the PCA 64 + 64 model will be added after its submission.

## 5. Reproducing the results

1. Open the notebook `notebooks/mmctr_pipeline.ipynb` on Kaggle (GPU, Internet on) and attach the MicroLens data.
2. Run sections 1 to 3 (setup: FuxiCTR 2.3.10, official code, data links, helper functions).
3. Build the Task 1 embeddings, then create a configuration and train, with a new experiment number each time (never overwrite configuration 01):

   ```python
   fabriquer_embeddings("MicroLens_1M_x2_pca64x2", mode="separee")   # Task 1: PCA 64 + 64
   NUM = "07"
   creer_config(NUM, emb_dir="MicroLens_1M_x2_pca64x2")
   ```
   ```bash
   python -u run_param_tuner.py --config config/DIN_microlens_mmctr_tuner_config_07.yaml --gpu 0 --tag 001
   ```
4. Predict the full test set and build the submission archive:

   ```python
   predire("07")      # writes prediction.csv (columns ID, Task1) and the ZIP
   ```
5. Submit the ZIP on Codabench: <https://www.codabench.org/competitions/5372/>.

## 6. Repository structure

```
.
├── README.md
├── notebooks/            # Kaggle notebook with outputs
├── src/                  # DIN.py, DIN_DCN.py, mmctr_dataloader.py
├── config/               # YAML configurations of every experiment
├── run_expid.py, run_param_tuner.py, prediction.py   # official scripts
├── results/              # validation result files (.csv)
├── docs/                 # graphical abstract
├── requirements.txt
└── LICENSE
```

## 7. Rules followed

- Task 1 and Task 2 are trained separately.
- A single neural network for CTR prediction: no ensemble, no tree-based model.
- No external dataset.
- The complete test set is used for evaluation.

## 8. References

1. *1st Place Solution of WWW 2025 EReL@MIR Workshop Multimodal CTR Prediction Challenge*, arXiv:2505.03543.
2. *Quadratic Interest Network for Multimodal Click-Through Rate Prediction*, arXiv:2504.17699.
3. G. Zhou et al., *Deep Interest Network for Click-Through Rate Prediction*, KDD 2018.
4. R. Wang et al., *DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems*, WWW 2021.

## 9. Acknowledgements and license

Built on the official challenge code (<https://github.com/reczoo/WWW2025_MMCTR_Challenge>) and the FuxiCTR library, both released under the Apache-2.0 license. Thanks to the organizers of the WWW 2025 EReL@MIR workshop and the authors of MicroLens.
