#!/usr/bin/env python
"""
Evaluate a trained model's robustness across a sweep of degradations.
Supports TensorFlow (.h5/TFLite) or PyTorch (.pt TorchScript state_dict) models.
Produces: robustness_grid.csv, robustness_heatmap.png, robustness_summary.json
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

BANDS = ["psfMag_u","psfMag_g","psfMag_r","psfMag_i","psfMag_z"]
FEATS = ["ra","dec"] + BANDS

def load_tf(model_path):
    import tensorflow as tf
    return tf.keras.models.load_model(model_path)

def predict_tf(model, X):
    return model.predict(X, verbose=0)

def load_tflite(model_path):
    import tensorflow as tf
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    return interpreter, input_details, output_details

def predict_tflite(itp, in_det, out_det, X):
    preds = []
    for i in range(X.shape[0]):
        xi = X[i:i+1].astype(in_det[0]["dtype"])
        itp.set_tensor(in_det[0]["index"], xi)
        itp.invoke()
        po = itp.get_tensor(out_det[0]["index"])
        preds.append(po[0])
    return np.vstack(preds)

def load_torch(model_path, in_len, num_classes):
    import torch, torch.nn as nn
    class CNN1D(nn.Module):
        def __init__(self, in_len, num_classes):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv1d(1, 32, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.BatchNorm1d(32),
                nn.Conv1d(32, 64, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.BatchNorm1d(64),
                nn.AdaptiveAvgPool1d(1),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(0.2),
                nn.Linear(64, 64),
                nn.ReLU(),
                nn.Linear(64, num_classes),
            )
        def forward(self, x):
            x = self.features(x)
            x = self.classifier(x)
            return x
    model = CNN1D(in_len, num_classes)
    sd = torch.load(model_path, map_location="cpu")
    model.load_state_dict(sd)
    model.eval()
    return model

def predict_torch(model, X):
    import torch
    with torch.no_grad():
        out = model(torch.tensor(X))
        probs = torch.softmax(out, dim=1).numpy()
    return probs

def degrade(df, noise_factor=0.0, zeropoint_sigma=0.0, seeing_scale=0.0,
            missing_prob=0.0, impute_with="median", jitter_radec=0.0):
    rng = np.random.default_rng(123)
    out = df.copy()
    zp_shifts = {b: rng.normal(0.0, zeropoint_sigma) for b in BANDS}
    for b in BANDS:
        eps = rng.normal(0.0, noise_factor, size=len(out))
        corr = rng.normal(0.0, noise_factor * seeing_scale, size=1)
        out[b] = out[b] + zp_shifts[b] + eps + corr[0]
    if missing_prob > 0:
        mask = rng.random((len(out), len(BANDS))) < missing_prob
        for i, b in enumerate(BANDS):
            out.loc[mask[:, i], b] = np.nan
        if impute_with == "median":
            for b in BANDS:
                out[b] = out[b].fillna(out[b].median())
        elif impute_with == "mean":
            for b in BANDS:
                out[b] = out[b].fillna(out[b].mean())
        elif impute_with == "drop":
            out = out.dropna(subset=BANDS)
        else:
            sentinel = 99.0
            for b in BANDS:
                out[b] = out[b].fillna(sentinel)
    if "ra" in out.columns and jitter_radec > 0:
        out["ra"] = out["ra"] + np.random.normal(0.0, jitter_radec, size=len(out))
    if "dec" in out.columns and jitter_radec > 0:
        out["dec"] = out["dec"] + np.random.normal(0.0, jitter_radec, size=len(out))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model-type", required=True, choices=["tf","tflite","torch"])
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--scaler", required=True)
    ap.add_argument("--label-encoder", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data)
    y_true_text = df["class"].astype(str).values
    scaler = joblib.load(args.scaler)
    le = joblib.load(args.label_encoder)
    y_true = le.transform(y_true_text)

    num_classes = len(le.classes_)
    if args.model_type == "tf":
        model = load_tf(args.model_path)
        pred_fn = lambda X: predict_tf(model, X)
    elif args.model_type == "tflite":
        itp, in_det, out_det = load_tflite(args.model_path)
        pred_fn = lambda X: predict_tflite(itp, in_det, out_det, X)
    else:
        in_len = len(FEATS)
        model = load_torch(args.model_path, in_len, num_classes)
        pred_fn = lambda X: predict_torch(model, X)

    grid = []
    for noise in [0.0, 0.05, 0.1, 0.2, 0.3]:
        for seeing in [0.0, 0.5, 1.0]:
            for miss in [0.0, 0.05, 0.1]:
                grid.append({"noise": noise, "seeing": seeing, "miss": miss})

    results = []
    for cfg in grid:
        ddf = degrade(df, noise_factor=cfg["noise"], seeing_scale=cfg["seeing"],
                      missing_prob=cfg["miss"], impute_with="median")
        X = ddf[FEATS].values.astype(np.float32)
        if args.model_type in ["tf","tflite"]:
            Xs = scaler.transform(X).reshape(len(ddf), len(FEATS), 1)
        else:
            Xs = scaler.transform(X)[:, None, :]
        probs = pred_fn(Xs)
        y_pred = probs.argmax(axis=1)
        acc = accuracy_score(y_true, y_pred)
        results.append({**cfg, "accuracy": float(acc)})
        print(f"noise={cfg['noise']}, seeing={cfg['seeing']}, miss={cfg['miss']} -> acc={acc:.4f}")

    pd.DataFrame(results).to_csv(outdir / "robustness_grid.csv", index=False)

    tbl = pd.DataFrame(results)
    sub = tbl[tbl["seeing"]==1.0].pivot(index="noise", columns="miss", values="accuracy").sort_index(ascending=True)
    plt.figure()
    im = plt.imshow(sub.values, aspect="auto")
    plt.colorbar(im)
    plt.xticks(range(sub.shape[1]), [f"{c:.2f}" for c in sub.columns])
    plt.yticks(range(sub.shape[0]), [f"{i:.2f}" for i in sub.index])
    plt.xlabel("Missing probability")
    plt.ylabel("Noise factor")
    plt.title("Accuracy under seeing=1.0")
    plt.tight_layout()
    plt.savefig(outdir / "robustness_heatmap.png")
    plt.close()

    (outdir / "robustness_summary.json").write_text(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
