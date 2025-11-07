#!/usr/bin/env python
# (content truncated here for brevity in this cell; same as previous message)
# Recreating from earlier cell due to kernel reset.
import argparse
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
BANDS = ["psfMag_u","psfMag_g","psfMag_r","psfMag_i","psfMag_z"]

def degrade(df, noise_factor=0.1, zeropoint_sigma=0.05, seeing_scale=1.0,
            missing_prob=0.0, impute_with="median", jitter_radec=0.0):
    out = df.copy()
    zp_shifts = {b: RNG.normal(0.0, zeropoint_sigma) for b in BANDS}
    for b in BANDS:
        eps = RNG.normal(0.0, noise_factor, size=len(out))
        corr = RNG.normal(0.0, noise_factor * seeing_scale, size=1)
        out[b] = out[b] + zp_shifts[b] + eps + corr[0]
    if missing_prob > 0:
        mask = RNG.random((len(out), len(BANDS))) < missing_prob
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
        out["ra"] = out["ra"] + RNG.normal(0.0, jitter_radec, size=len(out))
    if "dec" in out.columns and jitter_radec > 0:
        out["dec"] = out["dec"] + RNG.normal(0.0, jitter_radec, size=len(out))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--noise-factor", type=float, default=0.1)
    ap.add_argument("--zeropoint-sigma", type=float, default=0.05)
    ap.add_argument("--seeing-scale", type=float, default=0.0)
    ap.add_argument("--missing-prob", type=float, default=0.0)
    ap.add_argument("--impute-with", type=str, default="median", choices=["median","mean","drop","sentinel"])
    ap.add_argument("--jitter-radec", type=float, default=0.0)
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    out = degrade(df,
                  noise_factor=args.noise_factor,
                  zeropoint_sigma=args.zeropoint_sigma,
                  seeing_scale=args.seeing_scale,
                  missing_prob=args.missing_prob,
                  impute_with=args.impute_with,
                  jitter_radec=args.jitter_radec)
    out.to_csv(args.output, index=False)

if __name__ == "__main__":
    main()
