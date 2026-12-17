# Problem Statement 2 (Classification & Clustering): handoff for the report

Problem 2 is finished and tested. This file explains what was done, what the results are, and what to put in each part of the report. Every number below comes from `problem2/outputs/`. If you rerun the code you get the same numbers, because everything uses seed 42.

---

## 1. Files

```
lab3 PartA/
├── data/features_30_sec.csv        GTZAN features (1000 rows, 60 columns)
├── problem2/
│   ├── problem2.py                 all the code (well commented)
│   ├── test_problem2.py            11 unit tests (all pass)
│   ├── requirements.txt
│   └── outputs/                    created by running problem2.py
│       ├── summary.csv             final test-set table for the 3 models
│       ├── results.json            every metric + confusion matrices + chosen params
│       ├── sample_inference.csv    10 test clips: true vs predicted
│       ├── softmax_tuning.csv      validation grid for softmax
│       ├── kmeans_tuning.csv       validation grid for K-Means
│       ├── dbscan_tuning.csv       validation grid for DBSCAN
│       ├── cm_softmax.png  cm_kmeans.png  cm_dbscan.png   confusion matrices (test set)
│       ├── softmax_loss.png        training loss curve
│       ├── kmeans_tuning.png       val accuracy vs k (one line per PCA size)
│       ├── dbscan_tuning.png       val accuracy vs eps (one line per min_samples)
│       └── pca.png                 explained variance + 2-D scatter of training data
```

**How to run** (from the `lab3 PartA` folder, using the `.venv` I created with `uv`):

```
.venv\Scripts\python.exe problem2\problem2.py
.venv\Scripts\python.exe -m pytest problem2\test_problem2.py -v
```

On another machine: `pip install -r problem2/requirements.txt`, then `python problem2/problem2.py`. A run takes about 45 seconds.

**Where the data came from:** Kaggle needs a login, so the CSV was downloaded from a public GitHub copy of the Kaggle file. Two different GitHub copies were byte-for-byte identical. The file has 1000 rows, 100 per genre, and the exact columns the lab describes.

---

## 2. What was done (step by step, matching the lab sheet)

### 2.1 Data preparation
- Loaded `features_30_sec.csv` and dropped `filename` and `length`. That leaves **57 numeric features** plus the `label` column.
- Encoded the genre labels as integers 0–9 in alphabetical order: blues, classical, country, disco, hiphop, jazz, metal, pop, reggae, rock.
- **Stratified split, seed 42:** first 70% train / 30% rest, then the rest split 50/50 into validation and test. The result is **700 / 150 / 150**, exactly **70 / 15 / 15 clips per genre**. The same split is used by all three models.
- **Standardization:** `StandardScaler` is fit on the **training set only** and then applied to validation and test, so no information leaks from val/test.

### 2.2 Softmax regression (implemented from scratch with NumPy)
- Model: `z = XW + b`, `p = softmax(z)`. W is a 57×10 matrix and b a vector of length 10.
- Loss: cross-entropy + L2 penalty `J = -(1/m) Σ log p_i[y_i] + (λ/2)||W||²`.
- Gradients: `dW = (1/m) Xᵀ(P − Y) + λW`, `db = (1/m) Σ (P − Y)`, where Y is the one-hot label matrix.
- Optimizer: **batch gradient descent**, 2000 epochs, weights initialised from N(0, 0.01).
- Numerical stability: the row max is subtracted before `exp`.
- **Tuning on validation:** learning rate ∈ {0.01, 0.05, 0.1, 0.5} × λ ∈ {0, 1e-4, 1e-3, 1e-2, 1e-1}, 20 combinations in total.
  **Chosen: lr = 0.1, λ = 0.001** (val accuracy 77.3%).
- Sanity check (extra): scikit-learn's `LogisticRegression` on the same data gets val 77.3% / test 76.0%. That is nearly the same as our model, so the from-scratch implementation is correct.

### 2.3 Clustering used as a classifier (K-Means and DBSCAN)
Both follow the 5 steps from the lab sheet:
1. **PCA:** fit on the scaled **training** samples only, then used to transform train, val and test.
2. **Clustering:** run on the reduced training samples only. **Labels are not used here.**
3. **Labeling:** each cluster gets the **majority genre** of the training samples inside it. DBSCAN noise points (label −1) are not used for labeling.
4. **Predicting:**
   - K-Means: the sample goes to the **nearest centroid**, and that cluster's genre is predicted.
   - DBSCAN: we find the **nearest core training sample** (with `NearestNeighbors` on `core_sample_indices_`) and predict that core sample's cluster's genre.
5. **Tuning:** every parameter combination is scored on the **validation** set. The best one is then evaluated **once** on the test set.

**K-Means grid:** PCA components ∈ {2, 5, 10, 15, 20, 30} × k ∈ {5, 10, 15, 20, 25, 30, 40, 50, 60, 80}, using `n_init=10` and `random_state=42`.
**Chosen: PCA = 15 components (84.3% of variance kept), k = 50** (val accuracy 54.7%).

**DBSCAN grid:** PCA components ∈ {2, 3, 5, 10, 15, 20} × min_samples ∈ {3, 5, 8, 10} × eps. The eps candidates come from the 5th–90th percentiles of the k-distance curve, where k-distance is the distance from each training point to its min_samples-th nearest neighbour. This is the standard heuristic for choosing eps, and it adapts eps to each PCA size. Combinations that produce fewer than 2 clusters are skipped.
**Chosen: PCA = 5 components (63.8% of variance), min_samples = 3, eps = 1.272.** This gives 33 clusters with **59.3% of the training points marked as noise** (val accuracy 42.0%).

---

## 3. Results (test set, 150 clips, macro averages)

| Model | Val accuracy | Test accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Softmax regression | 0.773 | **0.753** | 0.758 | 0.753 | 0.753 |
| K-Means (PCA 15, k=50) | 0.547 | 0.533 | 0.551 | 0.533 | 0.524 |
| DBSCAN (PCA 5, eps 1.27, min_samples 3) | 0.420 | 0.380 | 0.317 | 0.380 | 0.300 |
| *(reference) sklearn LogisticRegression* | 0.773 | 0.760 | – | – | – |

Training accuracy: softmax 86.1%, K-Means 56.4%, DBSCAN 42.3%.

**Confusion matrices:** use the images `cm_softmax.png`, `cm_kmeans.png` and `cm_dbscan.png`. Rows are the true genre and columns the predicted genre. Each row has 15 test clips.

Per-genre F1 on the test set (from the classification reports the script prints):

| Genre | Softmax | K-Means | DBSCAN |
|---|---|---|---|
| blues | 0.81 | 0.49 | 0.11 |
| classical | 0.93 | 0.82 | 0.57 |
| country | 0.69 | 0.53 | 0.43 |
| disco | 0.64 | 0.22 | 0.09 |
| hiphop | 0.65 | 0.62 | 0.11 |
| jazz | 0.77 | 0.32 | 0.19 |
| metal | 0.90 | 0.55 | 0.52 |
| pop | 0.90 | 0.80 | 0.61 |
| reggae | 0.61 | 0.56 | 0.36 |
| rock | 0.62 | 0.33 | 0.00 |

### Sample inference (put this in the "Sample inference test" section)
These are 10 random test clips (seed 42), from `sample_inference.csv`:

| True | Softmax (confidence) | K-Means | DBSCAN |
|---|---|---|---|
| classical | classical (0.83) | classical | classical |
| jazz | jazz (0.97) | jazz | classical |
| classical | classical (0.84) | classical | jazz |
| country | country (0.90) | reggae | country |
| country | country (0.89) | country | country |
| jazz | jazz (0.75) | jazz | jazz |
| disco | **hiphop** (0.73) | blues | hiphop |
| jazz | jazz (0.89) | blues | classical |
| blues | blues (0.995) | jazz | reggae |
| rock | rock (0.68) | blues | metal |

Softmax gets 9/10, K-Means 5/10 and DBSCAN 4/10. Softmax's one mistake (disco → hiphop) also has a lower confidence than most of its correct answers.

---

## 4. Comments to write (discussion section)

**Softmax regression**
- It is the best model at 75.3% test accuracy, against 10% for random guessing. Validation (77.3%) and test (75.3%) are close, so the tuning did not overfit the validation set.
- The easiest genres are **classical, metal and pop** (14/15 each). They have very distinctive timbre and energy: classical is quiet with low zero-crossing rate, metal is loud and noisy with a high spectral centroid, and pop is strongly produced and loud.
- The hardest genres are **rock, reggae, disco and hiphop**. The confusion matrix shows the mistakes go to musically related genres: rock ↔ country/metal, disco ↔ hiphop/pop, hiphop ↔ reggae/disco. These genres share rhythm and instrumentation, so clip-level averaged features cannot fully separate them.
- Training accuracy is 86% and test 75%, a small amount of overfitting. A little L2 (λ = 0.001) helped. A large λ (0.1) under-fits: val accuracy drops to 67%.
- Learning rate: 0.01 is too slow to converge in 2000 epochs (69% val). 0.1 is best. 0.5 fits the training data more (92% train) but does not generalize better.

**K-Means vs DBSCAN**
- K-Means (53.3%) is clearly better than DBSCAN (38.0%).
- K-Means needed **many more clusters than genres** (k = 50, not 10). With k = 10 it gets only about 37% on validation. Genres are not single round blobs in feature space; each genre consists of several sub-styles. Many small clusters followed by majority labeling act like a coarse nearest-prototype classifier. The `clusters_per_genre` field shows, for example, 8 clusters labeled hiphop and 7 labeled classical, but only 2 labeled metal and 2 labeled rock.
- DBSCAN struggles because GTZAN **has no clear density gaps between genres** (see the 2-D PCA scatter: everything overlaps except classical and part of metal). A large eps merges everything into one big cluster. A small eps marks most points as noise; the chosen model has 59% noise and only 210 core points. A single eps cannot fit regions of different density. DBSCAN therefore worked best with a low PCA dimension (5), because density estimates become unreliable in high dimensions (the curse of dimensionality).
- DBSCAN **never predicted "rock" correctly** (F1 = 0). Rock clips fall in the dense mixed middle region, and the clusters there have other majority labels. Most of its predictions pile up on metal, pop and country, which have compact dense regions.
- Practical differences: K-Means needs k and always assigns every point to a cluster. DBSCAN needs eps and min_samples, finds the number of clusters by itself and marks outliers. It is also much more sensitive to its parameters (see `dbscan_tuning.png`).

**Classification vs clustering-based classification**
- Softmax (supervised) beats both clustering approaches by more than 20 accuracy points. It **uses the labels to learn the decision boundaries directly**. Clustering ignores the labels while forming groups and only uses them afterwards for the majority vote, so a cluster that mixes two genres always gets at least one of them wrong.
- Clustering also works in PCA space (15 or 5 dimensions). PCA keeps the directions of largest variance, which are not necessarily the directions that separate genres. Softmax uses all 57 features.
- Clustering-based classification is still far above chance (10%). The unsupervised structure of the features does carry genre information, especially for classical and pop.

---

## 5. Data structures, algorithms and assumptions (required by the report)

**Data structures**
- NumPy arrays: feature matrices (n × 57), label vectors (n), weight matrix W (57 × 10), bias vector b (10), one-hot matrix Y (n × 10).
- Python dict `cluster_id → genre` for the majority-label mapping.
- A k-d tree / ball tree (from `sklearn.neighbors.NearestNeighbors`) over the DBSCAN core points, for the nearest-core lookup.
- pandas DataFrames for loading the CSV and for the tuning tables.

**Algorithms:** softmax regression with batch gradient descent (from scratch), PCA, K-Means (k-means++ initialisation, Lloyd iterations, 10 restarts), DBSCAN, nearest-neighbour search, grid search on a validation set.

**Assumptions / details to state**
1. Metrics are **macro-averaged**, which here equals weighted, because the test set has exactly 15 clips of every genre.
2. The scaler and PCA are fit on the training set only. Val and test are only transformed.
3. DBSCAN noise points in the training set are ignored when labeling clusters. Every val/test sample still gets a prediction, through its nearest core point, so no sample is left unclassified.
4. Ties in majority voting go to the label seen first, using Python's `Counter.most_common`.
5. Model selection uses validation **accuracy**. If two settings tie, the first one in the grid is kept.
6. **Dataset quirk:** GTZAN has known duplicate clips. 26 rows of the CSV have exactly the same 57 features as another row, mostly in metal: for example metal.00040–00045, and also disco.00098/99 and reggae.00081/82. We kept the data unchanged as the lab asks. Note that a few of these duplicates fall on both sides of the split, which can slightly inflate scores for metal/pop.

**Extra work (worth mentioning)**
- Softmax written from scratch, with its gradient checked numerically in a unit test and its results compared with scikit-learn.
- 11 unit tests (`test_problem2.py`). They cover the split sizes and stratification, disjointness, the softmax gradient, the majority labeling, DBSCAN's nearest-core prediction, PCA being fit only on training data, and the metric calculations.
- Tuning plots, a PCA explained-variance plot and a 2-D PCA visualisation of the genres.

---

## 6. Suggested layout for the Problem 2 part of the report

1. Dataset and preprocessing (section 2.1 + the duplicate-row note)
2. Softmax regression: method, tuning table (`softmax_tuning.csv`), loss curve, test metrics, confusion matrix, comments
3. K-Means classifier: method, tuning plot, chosen parameters, test metrics, confusion matrix
4. DBSCAN classifier: method, eps heuristic, tuning plot, chosen parameters, test metrics, confusion matrix
5. Comparison table (section 3) + discussion (section 4)
6. Sample inference table
7. Data structures / algorithms / assumptions / extra work (section 5)
