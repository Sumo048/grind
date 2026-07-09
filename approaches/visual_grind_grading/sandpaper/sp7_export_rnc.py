"""Train the RNC sandpaper grader on the FULL seam set and serialize it.

The grading methods are otherwise trained per-fold and thrown away (only
embeddings/results are cached). This exports a single deployable RNC grader
checkpoint so it can be hosted on Hugging Face and reloaded elsewhere.

Recipe is IDENTICAL to the validated sp4 run (RNC loss, temp 0.1, Adam 1e-3
wd 1e-4, EP=50, seed 0, K=30 per (grit,angle) stratified subsample, seam
region) — the fold that scored leave-angle-out rho ~0.93 vs true grit.

Model = frozen recipe, trained on ALL grits/angles (no held-out fold) so the
anchors span the full grit range. Readout = anchor-distance soft ordinal:
  z = normalize(Enc(illum_norm(x)))          # (N,32)
  w = softmax(z @ anchors.T / tau)           # (N, n_grit)
  grade = w @ grit_classes                   # scalar in [0, n_grit-1]
Ra is recovered via Ra_by_grit (per-grit mean Ra from the dataset).

Out: outputs/rnc_grader/rnc_sandpaper_grader.pt
Run: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
     ../../../.venv/bin/python sp7_export_rnc.py
"""
from __future__ import annotations
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import sp4_run_methods as S            # load_subsampled, _train_enc (validated recipe)
import shared_grading as sg           # Enc, rnc, illum_norm, DEV

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "outputs" / "rnc_grader"
OUT.mkdir(parents=True, exist_ok=True)
DEV = sg.DEV
TAU = 0.1
EP = int(os.environ.get("SP4_EP_CON", 50))
SEED = 0


def encode(net, X, bs=512):
    net.eval(); outs = []
    with torch.no_grad():
        for k in range(0, len(X), bs):
            xb = torch.from_numpy(X[k:k + bs]).to(DEV)
            z = net(sg.illum_norm(xb)).float()
            outs.append(F.normalize(z, dim=1).cpu().numpy())
    return np.concatenate(outs)


def main():
    data = S.load_subsampled()["seam"]
    X, P, Ra = data["X"], data["P"], data["Ra"]
    print(f"seam patches N={len(P)}  grits={sorted(set(P.tolist()))}  angles={len(set(data['angle'].tolist()))}")

    net = S._train_enc(X, P, sg.rnc, EP, SEED)     # verbatim RNC training
    Z = encode(net, X)

    grit_classes = np.array(sorted(set(P.tolist())), dtype=np.int64)
    anchors = np.stack([Z[P == c].mean(0) for c in grit_classes])
    anchors /= (np.linalg.norm(anchors, axis=1, keepdims=True) + 1e-9)
    Ra_by_grit = {int(c): float(np.nanmean(Ra[P == c])) for c in grit_classes}

    # sanity: soft-ordinal prediction on the training set vs true grit
    w = np.exp((Z @ anchors.T) / TAU); w /= w.sum(1, keepdims=True)
    pred = w @ grit_classes.astype(np.float32)
    from scipy.stats import spearmanr
    rho = spearmanr(pred, P).correlation
    print(f"train soft-ordinal rho vs grit = {rho:+.3f}  (Ra_by_grit={Ra_by_grit})")

    ckpt = dict(
        arch="Enc", dim=32, tau=TAU,
        state_dict={k: v.cpu() for k, v in net.state_dict().items()},
        grit_classes=grit_classes,
        anchors=anchors.astype(np.float32),
        Ra_by_grit=Ra_by_grit,
        region="seam",
        input_spec="(N,3,64,64) float in [0,1], RGB; preprocess = illum_norm "
                   "(per-patch (x-mean)/std over H,W)",
        readout="grade = softmax(normalize(Enc(illum_norm(x))) @ anchors.T / tau) @ grit_classes",
        recipe=f"RNC loss temp {TAU}, Adam 1e-3 wd 1e-4, EP={EP}, seed={SEED}, "
               "K=30/(grit,angle) subsample, seam region",
        note="Validated leave-angle-out rho~0.93 vs true grit (see reports/multisession_grading + sp4_rnc.json). "
             "Trained here on all grits/angles for deployment.",
        train_rho=float(rho),
    )
    p = OUT / "rnc_sandpaper_grader.pt"
    torch.save(ckpt, p)
    print(f"wrote {p}  ({p.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    main()
