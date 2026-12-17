"""
Lab 3 - Part A, Problem Statement 2: Classification & Clustering on GTZAN.

Pipeline
--------
1. Load features_30_sec.csv, drop `filename` and `length`, encode the genre labels.
2. Stratified 70 / 15 / 15 split (train / validation / test) with random seed 42.
   The SAME split is used by every model.
3. Softmax regression (implemented from scratch with NumPy, trained with batch
   gradient descent on the cross-entropy loss + optional L2 penalty).
   Learning rate and L2 strength are tuned on the validation set.
4. Clustering used as a classifier (K-Means and DBSCAN):
     a. scale features, fit PCA on the TRAINING samples only, reduce train/val/test
     b. cluster the reduced training samples only (labels are not used)
     c. label each cluster with the majority genre of its training samples
     d. predict val/test samples: K-Means -> nearest centroid,
                                  DBSCAN  -> cluster of the nearest CORE training sample
     e. tune parameters on validation, evaluate the chosen model ONCE on test
5. Report accuracy, precision, recall, F1 (macro) and confusion matrices, save plots,
   print a sample inference table, and write everything to outputs/.

Run:   python problem2.py            (from this folder, or pass --data PATH)
"""

import argparse
import json
import os
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # save figures to files, no GUI window needed
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support, classification_report)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder, StandardScaler

SEED = 42
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA = os.path.join(HERE, "..", "data", "features_30_sec.csv")
OUT_DIR = os.path.join(HERE, "outputs")


# ----------------------------------------------------------------------------
# 1. Data loading and splitting
# ----------------------------------------------------------------------------
def load_data(path):
    """Return X (n x 57 float array), y (n int labels), feature names, class names."""
    df = pd.read_csv(path)
    df = df.drop(columns=["filename", "length"])          # required by the lab
    X = df.drop(columns=["label"]).to_numpy(dtype=float)
    encoder = LabelEncoder()
    y = encoder.fit_transform(df["label"])                 # blues=0 ... rock=9
    feature_names = list(df.drop(columns=["label"]).columns)
    return X, y, feature_names, list(encoder.classes_)


def split_data(X, y, seed=SEED):
    """Stratified 70/15/15 split.

    First take 70% for training, then split the remaining 30% in half, both
    times stratified by class so each genre keeps the same proportion.
    """
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=seed)
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=seed)
    return X_train, X_val, X_test, y_train, y_val, y_test


# ----------------------------------------------------------------------------
# 2. Metrics helper
# ----------------------------------------------------------------------------
def evaluate(y_true, y_pred, n_classes):
    """Accuracy + macro precision/recall/F1 + confusion matrix."""
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", labels=range(n_classes), zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(p),
        "recall": float(r),
        "f1": float(f),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=range(n_classes)).tolist(),
    }


# ----------------------------------------------------------------------------
# 3. Softmax regression (from scratch)
# ----------------------------------------------------------------------------
class SoftmaxRegression:
    """Multinomial logistic regression trained with batch gradient descent.

    Model:   z = X W + b ,   p = softmax(z)
    Loss:    J = -(1/m) * sum_i log p_i[y_i]  +  (lam/2) * ||W||^2
    Grad:    dJ/dW = (1/m) X^T (P - Y_onehot) + lam * W
             dJ/db = (1/m) sum_i (P - Y_onehot)
    Data structures: W is a (n_features x n_classes) matrix, b a (n_classes,) vector.
    """

    def __init__(self, lr=0.1, lam=0.0, epochs=2000, seed=SEED):
        self.lr, self.lam, self.epochs, self.seed = lr, lam, epochs, seed
        self.W = None
        self.b = None
        self.loss_history = []

    @staticmethod
    def softmax(z):
        z = z - z.max(axis=1, keepdims=True)   # subtract row max for numerical stability
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def loss_and_grad(self, X, Y):
        """Cross-entropy loss and gradients for one-hot targets Y."""
        m = X.shape[0]
        P = self.softmax(X @ self.W + self.b)
        loss = -np.sum(Y * np.log(P + 1e-12)) / m + 0.5 * self.lam * np.sum(self.W ** 2)
        diff = (P - Y) / m
        dW = X.T @ diff + self.lam * self.W
        db = diff.sum(axis=0)
        return loss, dW, db

    def fit(self, X, y, n_classes=None):
        n_classes = n_classes or int(y.max()) + 1
        rng = np.random.default_rng(self.seed)
        self.W = rng.normal(0, 0.01, size=(X.shape[1], n_classes))
        self.b = np.zeros(n_classes)
        Y = np.eye(n_classes)[y]                # one-hot encoding of labels
        self.loss_history = []
        for _ in range(self.epochs):
            loss, dW, db = self.loss_and_grad(X, Y)
            self.W -= self.lr * dW
            self.b -= self.lr * db
            self.loss_history.append(loss)
        return self

    def predict_proba(self, X):
        return self.softmax(X @ self.W + self.b)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)


def tune_softmax(Xtr, ytr, Xva, yva, n_classes):
    """Grid-search learning rate and L2 strength on the validation set."""
    rows, best = [], None
    for lr in [0.01, 0.05, 0.1, 0.5]:
        for lam in [0.0, 1e-4, 1e-3, 1e-2, 1e-1]:
            model = SoftmaxRegression(lr=lr, lam=lam, epochs=2000).fit(Xtr, ytr, n_classes)
            acc = accuracy_score(yva, model.predict(Xva))
            rows.append({"lr": lr, "lambda": lam, "val_accuracy": acc,
                         "train_accuracy": accuracy_score(ytr, model.predict(Xtr))})
            if best is None or acc > best[0]:
                best = (acc, lr, lam, model)
    return best, pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 4. Clustering-based classification
# ----------------------------------------------------------------------------
def majority_label_map(cluster_ids, y):
    """For every cluster id (ignoring DBSCAN noise = -1) return its most frequent label."""
    mapping = {}
    for c in np.unique(cluster_ids):
        if c == -1:
            continue
        mapping[int(c)] = int(Counter(y[cluster_ids == c]).most_common(1)[0][0])
    return mapping


class KMeansClassifier:
    """K-Means on the PCA-reduced training data, cluster -> majority label."""

    def __init__(self, k, seed=SEED):
        self.k, self.seed = k, seed

    def fit(self, Z, y):
        self.km = KMeans(n_clusters=self.k, n_init=10, random_state=self.seed).fit(Z)  # no labels used
        self.label_map = majority_label_map(self.km.labels_, y)                      # labels used only here
        return self

    def predict(self, Z):
        clusters = self.km.predict(Z)          # index of nearest centroid
        return np.array([self.label_map[c] for c in clusters])


class DBSCANClassifier:
    """DBSCAN on the PCA-reduced training data.

    Noise training points (cluster -1) are not used for labeling. A new sample
    gets the cluster of its nearest CORE training sample, then that cluster's label.
    """

    def __init__(self, eps, min_samples):
        self.eps, self.min_samples = eps, min_samples

    def fit(self, Z, y):
        self.db = DBSCAN(eps=self.eps, min_samples=self.min_samples).fit(Z)   # no labels used
        labels = self.db.labels_
        self.n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        self.noise_ratio = float(np.mean(labels == -1))
        self.label_map = majority_label_map(labels, y)
        core_idx = self.db.core_sample_indices_
        self.core_points = Z[core_idx]
        self.core_clusters = labels[core_idx]
        if len(core_idx) > 0:
            self.nn = NearestNeighbors(n_neighbors=1).fit(self.core_points)
        return self

    def predict(self, Z):
        if self.n_clusters == 0:
            raise ValueError("DBSCAN found no clusters")
        _, idx = self.nn.kneighbors(Z)
        clusters = self.core_clusters[idx[:, 0]]
        return np.array([self.label_map[c] for c in clusters])


def pca_reduce(Xtr_s, Xva_s, Xte_s, n_components):
    """Fit PCA on (already scaled) TRAINING data only, then transform all three sets."""
    pca = PCA(n_components=n_components, random_state=SEED).fit(Xtr_s)
    return pca, pca.transform(Xtr_s), pca.transform(Xva_s), pca.transform(Xte_s)


def tune_kmeans(Xtr_s, Xva_s, Xte_s, ytr, yva):
    rows, best = [], None
    for nc in [2, 5, 10, 15, 20, 30]:
        _, Ztr, Zva, _ = pca_reduce(Xtr_s, Xva_s, Xte_s, nc)
        for k in [5, 10, 15, 20, 25, 30, 40, 50, 60, 80]:
            clf = KMeansClassifier(k).fit(Ztr, ytr)
            acc = accuracy_score(yva, clf.predict(Zva))
            rows.append({"pca_components": nc, "k": k, "val_accuracy": acc,
                         "train_accuracy": accuracy_score(ytr, clf.predict(Ztr))})
            if best is None or acc > best[0]:
                best = (acc, nc, k)
    return best, pd.DataFrame(rows)


def tune_dbscan(Xtr_s, Xva_s, Xte_s, ytr, yva):
    """Grid over PCA size, min_samples, and eps.

    eps candidates are taken from percentiles of the k-distance curve of the
    training data (classic DBSCAN heuristic), so they adapt to the PCA size.
    Configurations with fewer than 2 clusters are skipped.
    """
    rows, best = [], None
    for nc in [2, 3, 5, 10, 15, 20]:
        _, Ztr, Zva, _ = pca_reduce(Xtr_s, Xva_s, Xte_s, nc)
        for ms in [3, 5, 8, 10]:
            dists, _ = NearestNeighbors(n_neighbors=ms).fit(Ztr).kneighbors(Ztr)
            kdist = dists[:, -1]
            for pct in [5, 10, 20, 30, 40, 50, 60, 70, 80, 90]:
                eps = float(np.percentile(kdist, pct))
                clf = DBSCANClassifier(eps, ms).fit(Ztr, ytr)
                if clf.n_clusters < 2:
                    rows.append({"pca_components": nc, "min_samples": ms, "eps": eps,
                                 "eps_percentile": pct, "n_clusters": clf.n_clusters,
                                 "noise_ratio": clf.noise_ratio, "val_accuracy": np.nan})
                    continue
                acc = accuracy_score(yva, clf.predict(Zva))
                rows.append({"pca_components": nc, "min_samples": ms, "eps": eps,
                             "eps_percentile": pct, "n_clusters": clf.n_clusters,
                             "noise_ratio": clf.noise_ratio, "val_accuracy": acc})
                if best is None or acc > best[0]:
                    best = (acc, nc, ms, eps)
    return best, pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 5. Plotting helpers
# ----------------------------------------------------------------------------
def plot_confusion(cm, classes, title, path):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_lines(df, x, y, group, title, path, xlabel=None):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for g, sub in df.groupby(group):
        sub = sub.dropna(subset=[y]).sort_values(x)
        ax.plot(sub[x], sub[y], marker="o", label=f"{group}={g}")
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(y)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------
# 6. Main experiment
# ----------------------------------------------------------------------------
def main(data_path=DEFAULT_DATA, out_dir=OUT_DIR):
    os.makedirs(out_dir, exist_ok=True)
    X, y, feat_names, classes = load_data(data_path)
    K = len(classes)
    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features, {K} classes")

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    print(f"Split  : train={len(y_train)}  val={len(y_val)}  test={len(y_test)}")
    print("Train per-class counts:", np.bincount(y_train).tolist())

    # Standardize with statistics from the TRAINING set only (no leakage).
    scaler = StandardScaler().fit(X_train)
    Xtr_s, Xva_s, Xte_s = scaler.transform(X_train), scaler.transform(X_val), scaler.transform(X_test)

    results = {"split": {"train": len(y_train), "val": len(y_val), "test": len(y_test)}}

    # ---------------- Softmax regression ----------------
    print("\n=== Softmax regression (from scratch, batch GD) ===")
    (sm_val_acc, lr, lam, sm), sm_grid = tune_softmax(Xtr_s, y_train, Xva_s, y_val, K)
    sm_grid.to_csv(os.path.join(out_dir, "softmax_tuning.csv"), index=False)
    print(f"Best on validation: lr={lr}, lambda={lam}, val_acc={sm_val_acc:.4f}")
    sm_pred = sm.predict(Xte_s)
    results["softmax"] = {"params": {"lr": lr, "lambda": lam, "epochs": 2000},
                          "val_accuracy": sm_val_acc,
                          "train_accuracy": float(accuracy_score(y_train, sm.predict(Xtr_s))),
                          "test": evaluate(y_test, sm_pred, K)}
    print(classification_report(y_test, sm_pred, target_names=classes, zero_division=0))

    # Training loss curve of the chosen model
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(sm.loss_history)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Cross-entropy loss")
    ax.set_title(f"Softmax training loss (lr={lr}, lambda={lam})")
    ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "softmax_loss.png"), dpi=150); plt.close(fig)

    # Sanity check against scikit-learn's multinomial logistic regression
    sk = LogisticRegression(max_iter=5000).fit(Xtr_s, y_train)
    results["sklearn_logreg_reference"] = {
        "val_accuracy": float(accuracy_score(y_val, sk.predict(Xva_s))),
        "test": evaluate(y_test, sk.predict(Xte_s), K)}

    # ---------------- K-Means ----------------
    print("\n=== K-Means as a classifier ===")
    (km_val_acc, km_nc, km_k), km_grid = tune_kmeans(Xtr_s, Xva_s, Xte_s, y_train, y_val)
    km_grid.to_csv(os.path.join(out_dir, "kmeans_tuning.csv"), index=False)
    print(f"Best on validation: PCA={km_nc}, k={km_k}, val_acc={km_val_acc:.4f}")
    pca_km, Ztr, Zva, Zte = pca_reduce(Xtr_s, Xva_s, Xte_s, km_nc)
    km = KMeansClassifier(km_k).fit(Ztr, y_train)
    km_pred = km.predict(Zte)
    results["kmeans"] = {"params": {"pca_components": km_nc, "k": km_k,
                                    "explained_variance": float(pca_km.explained_variance_ratio_.sum())},
                         "val_accuracy": km_val_acc,
                         "train_accuracy": float(accuracy_score(y_train, km.predict(Ztr))),
                         "clusters_per_genre": {classes[g]: sum(1 for v in km.label_map.values() if v == g)
                                                for g in range(K)},
                         "test": evaluate(y_test, km_pred, K)}
    print(classification_report(y_test, km_pred, target_names=classes, zero_division=0))
    plot_lines(km_grid, "k", "val_accuracy", "pca_components",
               "K-Means: validation accuracy vs k", os.path.join(out_dir, "kmeans_tuning.png"))

    # ---------------- DBSCAN ----------------
    print("\n=== DBSCAN as a classifier ===")
    (db_val_acc, db_nc, db_ms, db_eps), db_grid = tune_dbscan(Xtr_s, Xva_s, Xte_s, y_train, y_val)
    db_grid.to_csv(os.path.join(out_dir, "dbscan_tuning.csv"), index=False)
    print(f"Best on validation: PCA={db_nc}, min_samples={db_ms}, eps={db_eps:.4f}, val_acc={db_val_acc:.4f}")
    pca_db, Ztr_d, Zva_d, Zte_d = pca_reduce(Xtr_s, Xva_s, Xte_s, db_nc)
    db = DBSCANClassifier(db_eps, db_ms).fit(Ztr_d, y_train)
    db_pred = db.predict(Zte_d)
    results["dbscan"] = {"params": {"pca_components": db_nc, "min_samples": db_ms, "eps": db_eps,
                                    "explained_variance": float(pca_db.explained_variance_ratio_.sum())},
                         "n_clusters": db.n_clusters, "noise_ratio_train": db.noise_ratio,
                         "n_core_points": int(len(db.core_points)),
                         "val_accuracy": db_val_acc,
                         "train_accuracy": float(accuracy_score(y_train, db.predict(Ztr_d))),
                         "genres_with_a_cluster": [classes[g] for g in sorted(set(db.label_map.values()))],
                         "test": evaluate(y_test, db_pred, K)}
    print(f"DBSCAN found {db.n_clusters} clusters, {db.noise_ratio:.1%} of training points are noise")
    print(classification_report(y_test, db_pred, target_names=classes, zero_division=0))
    plot_lines(db_grid[db_grid.pca_components == db_nc], "eps_percentile", "val_accuracy", "min_samples",
               f"DBSCAN (PCA={db_nc}): validation accuracy vs eps",
               os.path.join(out_dir, "dbscan_tuning.png"), xlabel="eps (percentile of k-distance)")

    # ---------------- Plots ----------------
    for name, key in [("Softmax regression", "softmax"), ("K-Means classifier", "kmeans"),
                      ("DBSCAN classifier", "dbscan")]:
        plot_confusion(results[key]["test"]["confusion_matrix"], classes,
                       f"{name} - test set", os.path.join(out_dir, f"cm_{key}.png"))

    # Explained variance of PCA (fit on train) and a 2-D view of the training data
    pca_full = PCA(random_state=SEED).fit(Xtr_s)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].plot(np.arange(1, len(pca_full.explained_variance_ratio_) + 1),
               np.cumsum(pca_full.explained_variance_ratio_), marker=".")
    ax[0].set_xlabel("Number of components"); ax[0].set_ylabel("Cumulative explained variance")
    ax[0].set_title("PCA on training set"); ax[0].grid(alpha=0.3)
    Z2 = pca_full.transform(Xtr_s)[:, :2]
    for g in range(K):
        ax[1].scatter(Z2[y_train == g, 0], Z2[y_train == g, 1], s=10, label=classes[g])
    ax[1].set_xlabel("PC1"); ax[1].set_ylabel("PC2"); ax[1].set_title("Training samples, first 2 PCs")
    ax[1].legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "pca.png"), dpi=150); plt.close(fig)

    # ---------------- Sample inference ----------------
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(y_test), size=10, replace=False)
    sample = pd.DataFrame({
        "test_index": idx,
        "true": [classes[i] for i in y_test[idx]],
        "softmax": [classes[i] for i in sm_pred[idx]],
        "softmax_confidence": np.round(sm.predict_proba(Xte_s[idx]).max(axis=1), 3),
        "kmeans": [classes[i] for i in km_pred[idx]],
        "dbscan": [classes[i] for i in db_pred[idx]],
    })
    sample.to_csv(os.path.join(out_dir, "sample_inference.csv"), index=False)
    print("\n=== Sample inference on 10 random test clips ===")
    print(sample.to_string(index=False))

    # ---------------- Summary ----------------
    summary = pd.DataFrame([
        {"model": name, "val_accuracy": results[k]["val_accuracy"],
         **{m: results[k]["test"][m] for m in ["accuracy", "precision", "recall", "f1"]}}
        for name, k in [("Softmax regression", "softmax"), ("K-Means", "kmeans"), ("DBSCAN", "dbscan")]])
    summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    print("\n=== Test-set summary (macro averages) ===")
    print(summary.round(4).to_string(index=False))

    results["classes"] = classes
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DEFAULT_DATA, help="path to features_30_sec.csv")
    ap.add_argument("--out", default=OUT_DIR, help="output folder for plots and tables")
    a = ap.parse_args()
    main(a.data, a.out)
