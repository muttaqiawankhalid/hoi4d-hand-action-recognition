import os, pickle, json, zipfile, random, warnings
import numpy as np, pandas as pd
from scipy.stats import skew, kurtosis, entropy
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, f1_score

warnings.filterwarnings("ignore")

ROOT = "data/Hand_pose"
ZIP = "data/HOI4D_annotations.zip"
N_OBJ, SEED, MIN_FRAMES = 20, 42, 4

seqs = {}
for hand in ["left", "right"]:
    base = f"{ROOT}/handpose_{hand}_hand"
    for dp, dn, fn in os.walk(base):
        pk = [f for f in fn if f.endswith(".pickle")]
        if pk:
            rel = os.path.relpath(dp, base).split(os.sep)
            if len(rel) == 7:
                seqs.setdefault(tuple(rel), {})[hand] = (dp, pk)

objects = sorted({(k[2], k[3]) for k in seqs})
random.seed(SEED)
chosen = set(random.sample(objects, N_OBJ))

def load(dp, pk):
    pk = sorted(pk, key=lambda f: int(os.path.splitext(f)[0]))
    return np.stack([pickle.load(open(os.path.join(dp, f), "rb"), encoding="latin1")["kps2D"] for f in pk])

def feats(sig, prefix):
    q25, q75 = np.percentile(sig, [25, 75], axis=0)
    d = np.diff(sig, axis=0)
    ent = []
    for c in range(sig.shape[1]):
        h, _ = np.histogram(sig[:, c], bins=10)
        ent.append(entropy(h + 1e-12))
    f = {
        "mean": sig.mean(0), "median": np.median(sig, 0), "std": sig.std(0), "var": sig.var(0),
        "min": sig.min(0), "max": sig.max(0), "ptp": np.ptp(sig, 0),
        "skew": skew(sig, 0), "kurt": kurtosis(sig, 0), "entropy": np.array(ent),
        "rms": np.sqrt((sig ** 2).mean(0)), "mad": np.abs(sig - sig.mean(0)).mean(0),
        "iqr": q75 - q25, "q25": q25, "q75": q75,
        "mean_abs_diff": np.abs(d).mean(0), "mean_diff": d.mean(0), "energy": (sig ** 2).sum(0),
    }
    return {f"{prefix}_s{i}_{n}": np.nan_to_num(v[i]) for n, v in f.items() for i in range(sig.shape[1])}

def idea2_signals(a):
    v = a[:, 1:, :] - a[:, 0:1, :]
    return np.concatenate([np.linalg.norm(v, axis=-1), np.arctan2(v[..., 1], v[..., 0])], axis=1)

z = zipfile.ZipFile(ZIP)
rows1, rows2 = [], []
skipped = 0
for k, hands in seqs.items():
    if (k[2], k[3]) not in chosen or "right" not in hands:
        continue
    path = "HOI4D_annotations/" + "/".join(k) + "/action/color.json"
    try:
        ann = json.loads(z.read(path))
    except KeyError:
        skipped += 1
        continue
    events = ann.get("events") or []
    if not events:
        skipped += 1
        continue
    a = load(*hands["right"])
    ids = np.sort([int(os.path.splitext(f)[0]) for f in hands["right"][1]])
    dur = (ann.get("info") or {}).get("duration") or max(ev["endTime"] for ev in events)
    fps = 300 / dur  # full video = 300 frames
    for ev in events:
        s, e = int(round(ev["startTime"] * fps)), int(round(ev["endTime"] * fps))
        seg = a[(ids >= s) & (ids < e)]
        if len(seg) < MIN_FRAMES:
            continue
        meta = dict(seq="/".join(k), object=f"{k[2]}_{k[3]}", task=k[6],
                    event=ev["event"].strip().lower(), n_frames=len(seg))
        rows1.append({**meta, **feats(seg.reshape(len(seg), -1), "R")})
        rows2.append({**meta, **feats(idea2_signals(seg), "R")})

d1, d2 = pd.DataFrame(rows1), pd.DataFrame(rows2)
d1.to_csv("segments_idea1.csv", index=False)
d2.to_csv("segments_idea2.csv", index=False)
print("Skipped sequences (no annotation):", skipped)
print("Segments:", len(d1))
print(d1["event"].value_counts())

meta_cols = ["seq", "object", "task", "event", "n_frames"]
for name, d in [("Idea 1 (joint x,y)", d1), ("Idea 2 (distance+angle)", d2)]:
    X = d.drop(columns=meta_cols).values
    y = d["event"].values
    g = d["object"].values
    pred = np.empty(len(y), dtype=object)
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        m = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)
        m.fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    print(f"\n{name}: accuracy={accuracy_score(y, pred):.3f}  macro-F1={f1_score(y, pred, average='macro'):.3f}")
