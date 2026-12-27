import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, f1_score, classification_report, ConfusionMatrixDisplay

SEED = 42
META = ["seq", "object", "task", "event", "n_frames"]
os.makedirs("results", exist_ok=True)
out = open("results/results.txt", "w")

def log(*a):
    print(*a, flush=True)
    print(*a, file=out, flush=True)

def models():
    return {
        "Baseline": DummyClassifier(strategy="most_frequent"),
        "LogReg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
        "SVM": make_pipeline(StandardScaler(), SVC()),
        "RandomForest": RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
    }

def score(y, p):
    return f"acc={accuracy_score(y, p):.3f} macroF1={f1_score(y, p, average='macro', zero_division=0):.3f}"

def cv(model, X, y, g):
    pred = np.empty(len(y), dtype=object)
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        pred[te] = model.fit(X[tr], y[tr]).predict(X[te])
    return pred

for idea in (1, 2):
    d = pd.read_csv(f"segments_idea{idea}.csv")
    X_df = d.drop(columns=META)
    X, y, g = X_df.values, d["event"].values, d["object"].values
    log(f"\n===== IDEA {idea}: {X.shape[0]} samples, {X.shape[1]} features, "
        f"missing={int(d.isna().sum().sum())}, duplicates={int(d.duplicated().sum())} =====")

    # Held-out split by object: 12 train, 4 validation, 4 test
    objs = np.random.RandomState(SEED).permutation(sorted(set(g)))
    te = np.isin(g, objs[:4])
    va = np.isin(g, objs[4:8])
    tr = ~(te | va)
    log(f"Split samples: train={tr.sum()} val={va.sum()} test={te.sum()}")
    log("Test objects:", ", ".join(objs[:4]))

    val = {}
    for name, m in models().items():
        p = m.fit(X[tr], y[tr]).predict(X[va])
        val[name] = f1_score(y[va], p, average="macro", zero_division=0)
        log(f"VAL  {name:13s} {score(y[va], p)}")
    best = max(val, key=val.get)
    for name in ["Baseline", best]:
        p = models()[name].fit(X[~te], y[~te]).predict(X[te])
        log(f"TEST {name:13s} {score(y[te], p)}")

    for name, m in models().items():
        pred = cv(m, X, y, g)
        log(f"CV5  {name:13s} {score(y, pred)}")
        if name == "RandomForest":
            log(classification_report(y, pred, digits=3, zero_division=0))
            fig, ax = plt.subplots(figsize=(10, 9))
            ConfusionMatrixDisplay.from_predictions(y, pred, ax=ax, xticks_rotation=45, cmap="Blues")
            ax.set_title(f"Random Forest, Idea {idea} (5-fold by object)")
            fig.tight_layout(); fig.savefig(f"results/confusion_idea{idea}.png", dpi=200); plt.close(fig)

    X_ne = X_df[[c for c in X_df.columns if not c.endswith("_energy")]].values
    log(f"CV5  RF without energy {score(y, cv(models()['RandomForest'], X_ne, y, g))}")

    if idea == 1:
        for col, title, fname in [("event", "Samples per action", "class_counts"),
                                  ("object", "Samples per object", "object_counts")]:
            fig, ax = plt.subplots(figsize=(10, 5))
            d[col].value_counts().plot.bar(ax=ax)
            ax.set_title(title); ax.set_xlabel(""); ax.set_ylabel("Count")
            fig.tight_layout(); fig.savefig(f"results/{fname}.png", dpi=200); plt.close(fig)
        order = d.groupby("event")["n_frames"].median().sort_values().index
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.boxplot([d.loc[d.event == e, "n_frames"] for e in order])
        ax.set_xticklabels(order)
        ax.set_title("Segment length per action"); ax.set_ylabel("Frames")
        plt.xticks(rotation=45)
        fig.tight_layout(); fig.savefig("results/segment_length.png", dpi=200); plt.close(fig)
        log("Frames per segment:\n" + d["n_frames"].describe().to_string())
        show = ["object", "event", "n_frames"] + list(X_df.columns[:4])
        log("Processed sample:\n" + d[show].head(5).to_string(index=False))

out.close()
import shutil
shutil.make_archive("results", "zip", "results")
print("\nDONE -> results.zip")
