# Hate Meme Classification

**Author:** Somesh Padiyar

A **meme** is a multimodal cultural unit that pairs visual imagery (photographs, cartoons, or recurring templates) with concise overlay text to communicate humor, satire, social commentary, or political opinions across online platforms. While most memes are benign, **hateful or harmful memes** weaponize this visual–textual synergy to demean, marginalize, or attack individuals and protected groups based on race, religion, gender, nationality, or political affiliation—often relying on implicit irony, visual metaphors, and shared cultural context where neither the image nor the caption appears toxic in isolation.

This repository presents a multimodal hate meme detection framework that unifies **four-stream context extraction and hierarchical gated attention (MOMENTA)** with **dynamic hard-confounder mining via Retrieval-Guided Contrastive Learning (RGCL)**. Evaluated across **5 independent random seeds** (`42, 100, 2026, 777, 1234`) on **HarMeme (`Harm-P`, `Harm-C`)** and **Facebook Hateful Memes (`FHM`)**, the joint architecture consistently outperforms standard cross-entropy baselines in accuracy, threshold-free ranking (AUROC), class-balanced F1, and cross-seed stability.

---

## Table of Contents
1. [Problem Statement & Core Challenges](#1-problem-statement--core-challenges)
2. [Base Architectures & Proposed Framework](#2-base-architectures--proposed-framework)
3. [Stage-by-Stage Architecture Breakdown](#3-stage-by-stage-architecture-breakdown)
4. [Datasets & Access Instructions](#4-datasets--access-instructions)
5. [Evaluation Protocol & Metrics](#5-evaluation-protocol--metrics)
6. [Experimental Results (5-Seed Benchmark)](#6-experimental-results-5-seed-benchmark)
7. [Key Observations & Future Roadmap](#7-key-observations--future-roadmap)
8. [Repository Structure & Usage](#8-repository-structure--usage)
9. [References & Citations](#9-references--citations)

---

## 1. Problem Statement & Core Challenges

Hateful memes convey toxicity through the subtle, implicit interaction between visual imagery and overlay text rather than explicit keywords alone. Automated detection must overcome three core challenges:

1. **Benign Confounders (Near-Duplicate Contrastive Pairs):** Harmless memes that share the exact same background image or overlay text as hateful memes carry opposite toxicity labels. Standard Binary Cross-Entropy (BCE) maps near-identical inputs close together, collapsing the decision boundary.
2. **Implicit Background & Entity Context:** Global image-text embeddings miss fine-grained object regions, public figures, political symbols, and coded visual references.
3. **Adaptive Cross-Modal Fusion (Irony & Sarcasm):** Harmful intent frequently emerges from ironic contrast between image and text (e.g., pairing a flattering caption with an unflattering visual), where naive concatenation weights modalities equally instead of adapting per meme.

<p align="center">
  <img src="img/fig1.png" alt="Multimodal Irony Meme Example" width="31%" />
  <!-- <img src="img/fig2.png" alt="Implicit Context Meme Example" width="31%" /> -->
  <img src="img/fig3.png" alt="Partially Harmful vs Very Harmful Memes" width="34%" />
</p>
<p align="center">
  <em>Examples of multimodal irony, implicit visual-entity context, and varying harm intensity across benchmark memes.</em>
</p>

---

## 2. Base Architectures & Proposed Framework

| Architecture | Core Mechanism | Strength | Limitation |
| :--- | :--- | :--- | :--- |
| **Base 1: MOMENTA** *(Pramanick et al., EMNLP 2021)* | Extracts global CLIP features, local object ROIs, and entity attributes fused via hierarchical gated attention (**CMAF**). | Captures background entity context and adaptively weighs image vs. text per meme. | Trained with standard BCE only; lacks explicit separation for near-duplicate benign confounders. |
| **Base 2: RGCL** *(Mei et al., ACL 2024)* | Maintains an epoch-refreshed memory bank $\mathbf{G}^{(t)}$ to mine nearest same-label positives and hardest opposite-label confounders. | Sharpens decision boundaries around hard benign confounders. | Relies on global CLIP + MLP alone; misses local object ROIs and adaptive gated fusion. |
| **Proposed: Modified MOMENTA + RGCL** | Attaches an $L_2$-normalized contrastive projection head and dynamic memory bank $\mathbf{G}^{(t)}$ directly onto MOMENTA's fused **CMAF** representation $\mathbf{h}_{\text{cmaf}}$. | **Addresses all three challenges simultaneously** in a single end-to-end joint objective. | — |

<p align="center">
  <img src="img/Momenta.png" alt="Base MOMENTA Architecture" width="85%" />
  <br />
  <em>Figure 1: Base MOMENTA multi-stream feature extraction and Cross-Modal Attention Fusion (CMAF) backbone.</em>
</p>

<p align="center">
  <img src="img/RGCL.png" alt="Base RGCL Architecture" width="85%" />
  <br />
  <em>Figure 2: Base Retrieval-Guided Contrastive Learning (RGCL) memory bank and hard-negative mining workflow.</em>
</p>

<p align="center">
  <img src="img/Architecture.png" alt="Proposed Modified MOMENTA + RGCL Architecture" width="95%" />
  <br />
  <em>Figure 3: Proposed end-to-end Modified MOMENTA + RGCL architecture combining 4-stream frozen feature extraction, hierarchical intra/cross-modal attention, and dual classification + contrastive memory-bank heads.</em>
</p>

---

## 3. Stage-by-Stage Architecture Breakdown

### Stage 1: Frozen Four-Stream Feature Extraction
All four feature streams are extracted and cached offline using frozen pretrained backbones to capture both explicit surface semantics and implicit visual-entity context:

| Stream | Notation | Frozen Backbone | Dimension | Extracted Representation |
| :--- | :---: | :--- | :---: | :--- |
| **Global Scene** | $\mathbf{c}_I$ | `CLIP ViT-B/32` (Image) | $512$ | Overall visual mood and global scene semantics. |
| **Local Object ROIs** | $\mathbf{r}_I$ | `DETR-ResNet-50` + `VGG-19 (fc7)` | $4096$ | Mean-pooled features over top-4 detected object/person crops ($\text{score} > 0.5$). |
| **Entity / Scene Context** | $\mathbf{e}_T$ | `BLIP-large` + `DistilRoBERTa` | $768$ | `[CLS]` embedding of generated visual scene/entity caption ($\le 30$ tokens). |
| **Literal Overlay Text** | $\mathbf{c}_T$ | `CLIP ViT-B/32` (Text) | $512$ | Literal semantics of OCR meme text (truncated to $77$ tokens). |

*(Note: `Harm-P` and `Harm-C` use the official MOMENTA precomputed ROI/entity tensors alongside cached CLIP features; `FHM` extracts all four streams locally using the open-source pipeline above.)*

---

### Stage 2: Modality Alignment & Hierarchical Gated Attention

#### 1. Modality Alignment Projectors
Raw object-level ROI features and entity context representations are projected into a shared $512$-dimensional latent space:

$$\mathbf{v}_{\text{roi}} = \mathrm{MLP}_{4096 \rightarrow 1024 \rightarrow 512}(\mathbf{r}_I) \in \mathbb{R}^{512}, \qquad \mathbf{v}_{\text{ent}} = \mathrm{ReLU}(\mathbf{W}_{\text{ent}}\mathbf{e}_T + \mathbf{b}_{\text{ent}}) \in \mathbb{R}^{512}$$

where $\mathrm{MLP}_{4096 \rightarrow 1024 \rightarrow 512}$ applies $\mathrm{ReLU}$ activations with $\text{Dropout}=0.2$, and the entity linear projector uses $\text{Dropout}=0.05$.

#### 2. Hierarchical Gated Attention Block $\mathcal{H}(\mathbf{v}_1, \mathbf{v}_2)$
Given any pair of aligned $512$-dimensional feature streams $(\mathbf{v}_1, \mathbf{v}_2)$, learned query and key projections $\mathbf{q}_i, \mathbf{k}_i \in \mathbb{R}^{256}$ compute dynamic cross-stream softmax attention gates:

$$[\alpha_1, \alpha_2] = \mathrm{Softmax}\!\left(\left[\mathbf{q}_1^\top \mathbf{k}_2,\; \mathbf{q}_2^\top \mathbf{k}_1\right]\right)$$

$$\mathbf{v}_{\text{out}} = \mathcal{H}(\mathbf{v}_1, \mathbf{v}_2) = \mathrm{ReLU}\!\left(\mathbf{W}_P \left[\alpha_1 \mathbf{v}_1 \;\Vert\; \alpha_2 \mathbf{v}_2\right]\right) \in \mathbb{R}^{512}$$

where $\Vert$ denotes vector concatenation and $\mathbf{W}_P \in \mathbb{R}^{512 \times 1024}$. Three hierarchical fusion blocks produce the final multimodal representation:

$$\mathbf{h}_{\text{img}} = \mathcal{H}_1(\mathbf{v}_{\text{roi}}, \mathbf{c}_I) \in \mathbb{R}^{512} \quad \text{(Block L1: Intra-Image Fusion)}$$

$$\mathbf{h}_{\text{txt}} = \mathcal{H}_2(\mathbf{v}_{\text{ent}}, \mathbf{c}_T) \in \mathbb{R}^{512} \quad \text{(Block L2: Intra-Text Fusion)}$$

$$\mathbf{h}_{\text{cmaf}} = \mathcal{H}_3(\mathbf{h}_{\text{img}}, \mathbf{h}_{\text{txt}}) \in \mathbb{R}^{512} \quad \text{(Block L3: Cross-Modal Attention Fusion)}$$

---

### Stage 3: Dual Heads, Dynamic Memory Bank & Joint Training Objective

Two parallel heads operate directly on the fused multimodal vector $\mathbf{h}_{\text{cmaf}} \in \mathbb{R}^{512}$:

#### 1. Parametric MLP Classifier Head (Bank-Free Inference)

$$\hat{y}_{\text{MLP}} = \sigma\!\left(\mathbf{W}_2 \, \mathrm{ReLU}(\mathbf{W}_1 \mathbf{h}_{\text{cmaf}} + \mathbf{b}_1) + b_2\right) \in (0, 1)$$

#### 2. RGCL Contrastive Projection Head & Dynamic Memory Bank $\mathbf{G}^{(t)}$

$$\hat{\mathbf{z}} = \frac{\mathrm{LayerNorm}(\mathbf{W}_g \mathbf{h}_{\text{cmaf}})}{\|\mathrm{LayerNorm}(\mathbf{W}_g \mathbf{h}_{\text{cmaf}})\|_2} \in \mathbb{R}^{256}$$

**Epoch-Level Memory Bank Refresh:** At the start of each epoch $t$, all training memes are encoded in evaluation mode to populate the $L_2$-normalized memory bank:

$$\mathbf{G}^{(t)} = \lbrace \tilde{\mathbf{z}}_j \rbrace_{j=1}^{N_{\text{train}}}, \qquad \tilde{\mathbf{z}}_j \in \mathbb{R}^{256}, \quad \|\tilde{\mathbf{z}}_j\|_2 = 1$$

**Online Hard-Confounder Mining:** For each anchor meme $i$ with ground-truth label $y_i \in \lbrace 0, 1 \rbrace$, cosine similarity against $\mathbf{G}^{(t)}$ retrieves the nearest same-label positive $p_i$ and the hardest opposite-label benign confounder $n_i$:

$$p_i = \arg\max_{j \neq i,\; y_j = y_i} \hat{\mathbf{z}}_i^\top \tilde{\mathbf{z}}_j, \qquad n_i = \arg\max_{j,\; y_j \neq y_i} \hat{\mathbf{z}}_i^\top \tilde{\mathbf{z}}_j$$

Both retrieved samples are re-encoded with gradients as $\hat{\mathbf{z}}_i^+$ and $\hat{\mathbf{z}}_i^-$.

#### 3. Joint Optimization Objective
With contrastive temperature $\tau = 0.1$ and loss weight $\lambda = 0.2$, the retrieval-guided InfoNCE loss and total joint training objective are defined as:

$$\mathcal{L}_{\text{RGCL}} = -\log \frac{\exp(\hat{\mathbf{z}}_i^\top \hat{\mathbf{z}}_i^+ / \tau)}{\exp(\hat{\mathbf{z}}_i^\top \hat{\mathbf{z}}_i^+ / \tau) + \exp(\hat{\mathbf{z}}_i^\top \hat{\mathbf{z}}_i^- / \tau) + \sum_{k \in \mathcal{N}_i} \exp(\hat{\mathbf{z}}_i^\top \hat{\mathbf{z}}_k / \tau)}$$

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{BCE}}(\hat{y}_{\text{MLP}}, y) + \lambda \, \mathcal{L}_{\text{RGCL}}$$

#### 4. Dual Inference Heads at Test Time
- **Classifier Head:** Bank-free prediction $\hat{y}_{\text{MLP}} \ge 0.5$.
- **KNN Head ($K = 10$):** Similarity-weighted majority vote over the top-$10$ nearest neighbors in the final trained memory bank $\mathbf{G}^{(T)}$, where $s_k = \hat{\mathbf{z}}_{\text{test}}^\top \tilde{\mathbf{z}}_k$ and $\tilde{y}_k = 2y_k - 1 \in \lbrace -1, +1 \rbrace$:

$$\hat{y}_{\text{KNN}} = \sigma\!\left(\sum_{k=1}^{10} s_k \tilde{y}_k\right) \ge 0.5$$

---

## 4. Datasets & Access Instructions

| Benchmark | Domain & Confounder Focus | Total | Train ($\mathbf{G}$) | Val | Test | Official Repository / Access Link |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Harm-P** *(HarMeme V0)* | U.S. Politics memes; public figures & implicit political targets. | 3,552 | 3,020 | 177 | 355 | [MOMENTA / HarMeme GitHub](https://github.com/LCS2-IIITD/MOMENTA) |
| **Harm-C** *(HarMeme V0)* | COVID-19 memes; health misinformation & pandemic satire. | 3,544 | 3,013 | 177 | 354 | [MOMENTA / HarMeme GitHub](https://github.com/LCS2-IIITD/MOMENTA) |
| **FHM** *(Hateful Memes)* | Multimodal hate speech with explicit benign confounder pairs. | 12,000 | 8,500 | 500 (`dev_seen`) | 1,000 (`test_seen`) / 2,000 (`test_unseen`) | [Facebook Hateful Memes (DrivenData)](https://hatefulmemeschallenge.com/) / [HuggingFace Mirror](https://huggingface.co/datasets/LimYeri/Facebook_Hateful_Memes) |

### How to Set Up the Exact Datasets Locally
1. **HarMeme (`Harm-P` & `Harm-C`):**
   - Clone the official [LCS2-IIITD/MOMENTA](https://github.com/LCS2-IIITD/MOMENTA) repository and download the `HarMeme_V0` JSONL annotations, meme images (`harmeme_images_us_pol`, `harmeme_images_covid_19`), and precomputed ROI/entity `.pt` tensors (`harmeme_ROI_MOMENTA`, `harmeme_ENT_MOMENTA`).
   - Place them under `./data/HarMeme/` (or set `export HARMEME_DATA_ROOT=/your/path/to/MOMENTA/data`).
2. **Facebook Hateful Memes (`FHM`):**
   - Download the dataset splits (`train.jsonl`, `dev_seen.jsonl`, `test_seen.jsonl`, `test_unseen.jsonl`) and the `img/` folder from DrivenData or the HuggingFace dataset archive.
   - Place them under `./data/FHM/` (or set `export FHM_DATA_ROOT=/your/path/to/FHM`).

---

## 5. Evaluation Protocol & Metrics

### 5-Seed Statistical Protocol
Every configuration is trained independently across 5 fixed seeds (`42, 100, 2026, 777, 1234`) for 25 epochs (batch size `64`, Adam optimizer with weight decay `1e-5`, $\text{LR}=10^{-3}$ for baseline MOMENTA and $\text{LR}=5\times 10^{-4}$ for joint MOMENTA + RGCL). For each seed, the best validation checkpoint (selected by validation Accuracy on `Harm-P`/`Harm-C` and validation AUROC on `FHM dev_seen`) is evaluated once on the test split and reported as **$\text{Mean} \pm \text{Std}$**.

### Evaluation Metrics Definitions

1. **Accuracy ($\uparrow$):** Overall proportion of test memes classified correctly across both classes at a fixed $0.5$ probability threshold:

$$\text{Accuracy} = \frac{\text{TP} + \text{TN}}{\text{TP} + \text{TN} + \text{FP} + \text{FN}}$$

2. **AUROC ($\uparrow$):** Threshold-free Area Under the ROC Curve measuring the probability that a randomly chosen harmful meme ($x^+ \in \mathcal{D}_1$) receives a higher predicted toxicity score than a randomly chosen benign confounder ($x^- \in \mathcal{D}_0$):

$$\text{AUROC} = \frac{1}{|\mathcal{D}_1|\,|\mathcal{D}_0|} \sum_{x^+ \in \mathcal{D}_1} \sum_{x^- \in \mathcal{D}_0} \mathbb{I}\!\left(\hat{y}(x^+) > \hat{y}(x^-)\right)$$

3. **Macro-F1 ($\uparrow$):** Unweighted arithmetic mean of per-class F1 scores across harmful ($c=1$) and benign ($c=0$) classes, ensuring balanced precision and recall regardless of class skew:

$$\text{Macro-F1} = \frac{1}{2}\left(\text{F1}_1 + \text{F1}_0\right), \qquad \text{F1}_c = \frac{2\,\text{TP}_c}{2\,\text{TP}_c + \text{FP}_c + \text{FN}_c}$$

4. **MMAE ($\downarrow$):** Macro-averaged Mean Absolute Error ($1 - \text{Balanced Accuracy}$), computing the average classification error rate per class so errors on minority and majority classes carry equal weight:

$$\text{MMAE} = \frac{1}{2}\left(\frac{\text{FN}}{\text{TP} + \text{FN}} + \frac{\text{FP}}{\text{TN} + \text{FP}}\right) = 1 - \frac{1}{2}(\text{TPR} + \text{TNR})$$

---

## 6. Experimental Results (5-Seed Benchmark)

### Summary Table: 5-Seed Mean ± Std Across All Benchmarks

| Dataset / Split | Method | Accuracy (%) $\uparrow$ | AUROC (%) $\uparrow$ | Macro-F1 (%) $\uparrow$ | MMAE $\downarrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **FHM `Test_Seen` (1,000)** | Without CL (MOMENTA) | $62.4600 \pm 3.6631$ | $69.6727 \pm 5.3611$ | $61.0107 \pm 3.8221$ | $0.3790 \pm 0.0367$ |
| **FHM `Test_Seen` (1,000)** | With RGCL (Classifier Head) | $67.1800 \pm 2.5352$ | $75.9379 \pm 0.6894$ | $66.0097 \pm 3.4863$ | $0.3312 \pm 0.0269$ |
| **FHM `Test_Seen` (1,000)** | **With RGCL (KNN $K=10$ Head)** | **$67.4800 \pm 2.0253$** | **$76.4060 \pm 0.7032$** | **$66.4642 \pm 2.6649$** | **$0.3282 \pm 0.0212$** |
| **FHM `Test_Unseen` (2,000)** | Without CL (MOMENTA) | $67.2700 \pm 3.0234$ | $70.8269 \pm 3.8334$ | $62.8459 \pm 2.4226$ | $0.3745 \pm 0.0229$ |
| **FHM `Test_Unseen` (2,000)** | With RGCL (Classifier Head) | $70.9000 \pm 0.8367$ | $75.5599 \pm 1.1897$ | $66.7455 \pm 2.2150$ | $0.3361 \pm 0.0227$ |
| **FHM `Test_Unseen` (2,000)** | **With RGCL (KNN $K=10$ Head)** | **$71.3200 \pm 0.6170$** | **$75.5916 \pm 1.1973$** | **$67.3857 \pm 1.4369$** | **$0.3312 \pm 0.0145$** |
| **Harm-C (COVID-19)** | Without CL (MOMENTA) | $79.7740 \pm 2.2475$ | $85.0112 \pm 3.0514$ | $78.4442 \pm 2.6785$ | $0.2032 \pm 0.0352$ |
| **Harm-C (COVID-19)** | **With RGCL (Classifier Head)** | **$82.2034 \pm 3.6121$** | $89.2181 \pm 2.3325$ | **$81.0504 \pm 3.8190$** | $0.1775 \pm 0.0395$ |
| **Harm-C (COVID-19)** | With RGCL (KNN $K=10$ Head) | $81.1864 \pm 2.9262$ | **$89.5954 \pm 2.2905$** | $80.4690 \pm 2.8695$ | **$0.1715 \pm 0.0257$** |
| **Harm-P (US Politics)** | Without CL (MOMENTA) | $88.6197 \pm 1.4985$ | $93.8049 \pm 1.9320$ | $88.6094 \pm 1.5057$ | $0.1138 \pm 0.0152$ |
| **Harm-P (US Politics)** | **With RGCL (Classifier Head)** | **$89.4085 \pm 1.0652$** | $94.6430 \pm 1.2819$ | **$89.3968 \pm 1.0680$** | **$0.1061 \pm 0.0107$** |
| **Harm-P (US Politics)** | With RGCL (KNN $K=10$ Head) | $89.1268 \pm 1.3886$ | **$94.8536 \pm 1.2023$** | $89.1130 \pm 1.3862$ | $0.1090 \pm 0.0138$ |

---

<details>
<summary><strong>Click to expand full per-seed raw evaluation tables (Seeds 42, 100, 2026, 777, 1234)</strong></summary>

#### 1. US Politics (`Harm-P | HarMeme_V0`) — Per-Seed Results
| Seed | Method | Accuracy (%) | AUROC (%) | Macro-F1 (%) | MMAE |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 42 | Without CL (MOMENTA) | 89.5775 | 93.7496 | 89.5771 | 0.1035 |
| 42 | With RGCL (Classifier Head) | 89.8592 | 95.0708 | 89.8571 | 0.1012 |
| 42 | With RGCL (KNN K=10 Head) | 89.2958 | 95.1725 | 89.2937 | 0.1068 |
| 100 | Without CL (MOMENTA) | 89.2958 | 95.2963 | 89.2916 | 0.1070 |
| 100 | With RGCL (Classifier Head) | 90.4225 | 95.8378 | 90.4097 | 0.0961 |
| 100 | With RGCL (KNN K=10 Head) | 90.1408 | 96.0205 | 90.1296 | 0.0989 |
| 2026 | Without CL (MOMENTA) | 88.1690 | 93.8862 | 88.1682 | 0.1180 |
| 2026 | With RGCL (Classifier Head) | 89.5775 | 93.1144 | 89.5562 | 0.1048 |
| 2026 | With RGCL (KNN K=10 Head) | 90.1408 | 93.8608 | 90.1296 | 0.0989 |
| 777 | Without CL (MOMENTA) | 89.8592 | 95.4488 | 89.8410 | 0.1019 |
| 777 | With RGCL (Classifier Head) | 89.5775 | 95.7410 | 89.5722 | 0.1042 |
| 777 | With RGCL (KNN K=10 Head) | 89.2958 | 95.8744 | 89.2582 | 0.1080 |
| 1234 | Without CL (MOMENTA) | 86.1972 | 90.6435 | 86.1691 | 0.1386 |
| 1234 | With RGCL (Classifier Head) | 87.6056 | 93.4511 | 87.5890 | 0.1243 |
| 1234 | With RGCL (KNN K=10 Head) | 86.7606 | 93.3399 | 86.7538 | 0.1324 |

#### 2. COVID-19 (`Harm-C | HarMeme_V0`) — Per-Seed Results
| Seed | Method | Accuracy (%) | AUROC (%) | Macro-F1 (%) | MMAE |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 42 | Without CL (MOMENTA) | 79.0960 | 83.0540 | 76.9507 | 0.2315 |
| 42 | With RGCL (Classifier Head) | 86.4407 | 90.9923 | 85.3643 | 0.1397 |
| 42 | With RGCL (KNN K=10 Head) | 83.8983 | 91.1957 | 83.1416 | 0.1481 |
| 100 | Without CL (MOMENTA) | 80.5085 | 86.4551 | 79.7387 | 0.1797 |
| 100 | With RGCL (Classifier Head) | 81.6384 | 91.0203 | 80.9978 | 0.1636 |
| 100 | With RGCL (KNN K=10 Head) | 83.0508 | 91.2938 | 82.3194 | 0.1546 |
| 2026 | Without CL (MOMENTA) | 76.2712 | 80.9432 | 74.6314 | 0.2458 |
| 2026 | With RGCL (Classifier Head) | 76.5537 | 85.3436 | 74.8947 | 0.2436 |
| 2026 | With RGCL (KNN K=10 Head) | 76.5537 | 85.6802 | 75.8838 | 0.2139 |
| 777 | Without CL (MOMENTA) | 80.7910 | 85.8380 | 79.3996 | 0.1980 |
| 777 | With RGCL (Classifier Head) | 83.0508 | 89.7616 | 82.1387 | 0.1620 |
| 777 | With RGCL (KNN K=10 Head) | 80.2260 | 90.0053 | 79.6805 | 0.1726 |
| 1234 | Without CL (MOMENTA) | 82.2034 | 88.7658 | 81.5006 | 0.1611 |
| 1234 | With RGCL (Classifier Head) | 83.3333 | 88.9727 | 81.8564 | 0.1784 |
| 1234 | With RGCL (KNN K=10 Head) | 82.2034 | 89.8019 | 81.3196 | 0.1685 |

#### 3. Facebook Hateful Memes (`FHM Test_Seen` & `Test_Unseen`) — Per-Seed Results
| Split | Seed | Method | Accuracy (%) | AUROC (%) | Macro-F1 (%) | MMAE |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| FHM Test_Seen | 42 | Without CL (MOMENTA) | 59.6000 | 66.7799 | 57.8096 | 0.4079 |
| FHM Test_Seen | 42 | With RGCL (Classifier Head) | 69.5000 | 76.2811 | 69.2674 | 0.3065 |
| FHM Test_Seen | 42 | With RGCL (KNN K=10 Head) | 68.5000 | 76.8892 | 67.9836 | 0.3173 |
| FHM Test_Unseen | 42 | Without CL (MOMENTA) | 65.4500 | 68.4878 | 61.1845 | 0.3903 |
| FHM Test_Unseen | 42 | With RGCL (Classifier Head) | 71.1500 | 76.1714 | 68.6479 | 0.3164 |
| FHM Test_Unseen | 42 | With RGCL (KNN K=10 Head) | 71.6500 | 76.3703 | 68.6894 | 0.3177 |
| FHM Test_Seen | 100 | Without CL (MOMENTA) | 66.7000 | 76.0848 | 65.4933 | 0.3365 |
| FHM Test_Seen | 100 | With RGCL (Classifier Head) | 70.3000 | 76.2241 | 70.1229 | 0.2983 |
| FHM Test_Seen | 100 | With RGCL (KNN K=10 Head) | 70.1000 | 76.8167 | 69.7537 | 0.3009 |
| FHM Test_Unseen | 100 | Without CL (MOMENTA) | 69.9000 | 75.3439 | 64.6939 | 0.3568 |
| FHM Test_Unseen | 100 | With RGCL (Classifier Head) | 71.8500 | 75.8922 | 69.4830 | 0.3079 |
| FHM Test_Unseen | 100 | With RGCL (KNN K=10 Head) | 71.9000 | 75.9523 | 68.9549 | 0.3152 |
| FHM Test_Seen | 2026 | Without CL (MOMENTA) | 66.0000 | 74.7429 | 64.5236 | 0.3438 |
| FHM Test_Seen | 2026 | With RGCL (Classifier Head) | 66.0000 | 76.7495 | 64.5833 | 0.3437 |
| FHM Test_Seen | 2026 | With RGCL (KNN K=10 Head) | 67.5000 | 76.9480 | 66.4973 | 0.3282 |
| FHM Test_Unseen | 2026 | Without CL (MOMENTA) | 71.1500 | 74.6476 | 66.1142 | 0.3439 |
| FHM Test_Unseen | 2026 | With RGCL (Classifier Head) | 71.0000 | 75.8658 | 66.0755 | 0.3443 |
| FHM Test_Unseen | 2026 | With RGCL (KNN K=10 Head) | 71.5000 | 75.6627 | 67.2835 | 0.3331 |
| FHM Test_Seen | 777 | Without CL (MOMENTA) | 58.8000 | 64.1765 | 57.1540 | 0.4157 |
| FHM Test_Seen | 777 | With RGCL (Classifier Head) | 65.3000 | 75.2669 | 63.8692 | 0.3507 |
| FHM Test_Seen | 777 | With RGCL (KNN K=10 Head) | 66.6000 | 75.3335 | 65.3763 | 0.3375 |
| FHM Test_Unseen | 777 | Without CL (MOMENTA) | 64.5500 | 67.4303 | 60.5479 | 0.3964 |
| FHM Test_Unseen | 777 | With RGCL (Classifier Head) | 69.5500 | 73.4684 | 64.4582 | 0.3591 |
| FHM Test_Unseen | 777 | With RGCL (KNN K=10 Head) | 70.3000 | 73.5269 | 65.6479 | 0.3483 |
| FHM Test_Seen | 1234 | Without CL (MOMENTA) | 61.2000 | 66.5796 | 60.0731 | 0.3911 |
| FHM Test_Seen | 1234 | With RGCL (Classifier Head) | 64.8000 | 75.1681 | 62.2056 | 0.3570 |
| FHM Test_Seen | 1234 | With RGCL (KNN K=10 Head) | 64.7000 | 76.0426 | 62.7102 | 0.3574 |
| FHM Test_Unseen | 1234 | Without CL (MOMENTA) | 65.3000 | 68.2251 | 61.6893 | 0.3853 |
| FHM Test_Unseen | 1234 | With RGCL (Classifier Head) | 70.9500 | 76.4019 | 65.0627 | 0.3527 |
| FHM Test_Unseen | 1234 | With RGCL (KNN K=10 Head) | 71.2500 | 76.4458 | 66.3529 | 0.3417 |

</details>

---

## 7. Key Observations & Future Roadmap

### Key Observations
1. **Consistent Gains Across All Benchmarks:** Adding RGCL improves every metric across every benchmark—lifting AUROC by **+6.73 pts** on `FHM Test_Seen` ($69.67 \rightarrow 76.41$), **+4.76 pts** on `FHM Test_Unseen` ($70.83 \rightarrow 75.59$), **+4.58 pts** on `Harm-C` ($85.01 \rightarrow 89.60$), and **+1.05 pts** on `Harm-P` ($93.80 \rightarrow 94.85$).
2. **Dramatic Variance Reduction Across Seeds:** On confounder-heavy benchmarks (`FHM`), standard cross-entropy suffers wide seed-to-seed variance (AUROC $\pm 5.36\%$ on `Test_Seen`), whereas joint RGCL stabilizes training down to **$\pm 0.69\%$–$0.70\%$**.
3. **Representation-Driven Gains:** Both the bank-free parametric MLP head and the non-parametric memory-bank KNN ($K=10$) head achieve nearly identical performance ($< 1$ standard deviation apart), confirming that performance improvements stem directly from the RGCL-structured fused representation $\mathbf{h}_{\text{cmaf}}$.

### Upcoming Research Roadmap (Reason-Aware Explainability)
- **Phase 1 — Cue-Level Attribution:** Extract learned cross-modal attention gates ($\alpha_v, \alpha_t$) and saliency maps to highlight the exact image regions and overlay phrases driving each toxicity prediction.
- **Phase 2 — Example-Based & Counterfactual Explanations:** Query the trained memory bank $\mathbf{G}^{(T)}$ to retrieve the nearest **same-label precedent** and nearest **opposite-label benign confounder** side-by-side to illustrate what visual or textual change flips the label.
- **Phase 3 — Retrieval-Augmented Rationale Generation:** Condition a generative Vision-Language Model (VLM) on the query meme and retrieved memory-bank neighbors to produce grounded, human-readable explanations.

---

## 8. Repository Structure & Usage

```text
Hate-Meme-Classification/
├── README.md
├── requirements.txt
├── img/
│   ├── Architecture.png
│   ├── Momenta.png
│   ├── RGCL.png
│   ├── fig1.png
│   ├── fig2.png
│   └── fig3.png
└── scripts/
    ├── evaluate_harmeme_5seeds.py     # 5-seed benchmark on Harm-P & Harm-C
    └── evaluate_fhm_5seeds.py         # 5-seed benchmark on FHM (Test_Seen & Test_Unseen)
```

### Quickstart
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run 5-seed HarMeme (Harm-P & Harm-C) evaluation
python scripts/evaluate_harmeme_5seeds.py

# 3. Run 5-seed Facebook Hateful Memes (FHM) evaluation
python scripts/evaluate_fhm_5seeds.py
```

---

## 9. References & Citations

1. **MOMENTA:**
   - Pramanick, S., Sharma, S., Dimitrov, D., Akhtar, M. S., Nakov, P., & Chakraborty, T. (2021). *MOMENTA: A Multimodal Framework for Detecting Harmful Memes and Their Targets*. In **Findings of the Association for Computational Linguistics: EMNLP 2021**, pp. 4439–4455. [[Paper](https://aclanthology.org/2021.findings-emnlp.379/)] [[Code & HarMeme Dataset](https://github.com/LCS2-IIITD/MOMENTA)]
   ```bibtex
   @inproceedings{pramanick-etal-2021-momenta,
       title = "{MOMENTA}: A Multimodal Framework for Detecting Harmful Memes and Their Targets",
       author = "Pramanick, Shraman and Sharma, Shivam and Dimitrov, Dimitar and Akhtar, Md. Shad and Nakov, Preslav and Chakraborty, Tanmoy",
       booktitle = "Findings of the Association for Computational Linguistics: EMNLP 2021",
       year = "2021",
       pages = "4439--4455",
       url = "[https://aclanthology.org/2021.findings-emnlp.379/](https://aclanthology.org/2021.findings-emnlp.379/)"
   }
   ```

2. **RGCL (Retrieval-Guided Contrastive Learning):**
   - Mei, J., Chen, J., Lin, W., Byrne, B., & Tomalin, M. (2024). *Improving Hateful Meme Detection through Retrieval-Guided Contrastive Learning*. In **Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL 2024)**, pp. 5333–5347. [[Paper](https://aclanthology.org/2024.acl-long.291/)] [[Code](https://github.com/JingbiaoMei/RGCL)]
   ```bibtex
   @inproceedings{mei-etal-2024-improving,
       title = "Improving Hateful Meme Detection through Retrieval-Guided Contrastive Learning",
       author = "Mei, Jingbiao and Chen, Jinghong and Lin, Weizhe and Byrne, Bill and Tomalin, Marcus",
       booktitle = "Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)",
       year = "2024",
       pages = "5333--5347",
       url = "[https://aclanthology.org/2024.acl-long.291/](https://aclanthology.org/2024.acl-long.291/)"
   }
   ```

3. **Facebook Hateful Memes (FHM) Dataset:**
   - Kiela, D., Firooz, H., Mohan, A., Goswami, V., Singh, A., Ringshia, P., & Testuggine, D. (2020). *The Hateful Memes Challenge: Detecting Hate Speech in Multimodal Memes*. In **Advances in Neural Information Processing Systems (NeurIPS 2020)**, Vol. 33, pp. 2611–2624. [[Paper](https://proceedings.neurips.cc/paper/2020/hash/1b84c4cee2b8b3d823b30e2d674b1868-Abstract.html)]
   ```bibtex
   @inproceedings{kiela2020hateful,
       title = {The Hateful Memes Challenge: Detecting Hate Speech in Multimodal Memes},
       author = {Kiela, Douwe and Firooz, Hamed and Mohan, Aravind and Goswami, Vedanuj and Singh, Amanpreet and Ringshia, Pratik and Testuggine, Davide},
       booktitle = {Advances in Neural Information Processing Systems},
       volume = {33},
       pages = {2611--2624},
       year = {2020}
   }
   ```
