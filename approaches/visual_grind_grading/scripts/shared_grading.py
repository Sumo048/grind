"""Shared grading pieces, extracted VERBATIM from p21_native_overlap.py.

Single source of truth so SupCon and RNC (p25) are apples-to-apples: identical
encoder, init scheme, illumination norm, native-overlap patch selection, LOPO folds,
anchor-distance inference, seeded_z harness, and non-ROI control. The ONLY thing a
caller varies is the training loss (passed as `loss_fn`).

Nothing here changed from p21 except:
  - `supcon_perpass` -> `train_perpass(..., loss_fn)`  (loss is now a parameter),
  - data gathering factored into `gather_early()` with an npz cache (resumable),
  - `seeded_z` takes an explicit `seeds` list.
p21 itself is left untouched (committed baseline).
"""
from __future__ import annotations

import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

HERE = Path(__file__).parent
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from grind.io_mcap import read_images  # noqa: E402

OUT = ROOT / "approaches/visual_grind_grading/outputs"
CACHE = ROOT / "approaches/visual_grind_grading/cache"
SEL = OUT / "frames_endsel"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
IMG_H, IMG_W = 720, 1280

# ---- p13 (clean-frame gate), loaded like p21 does ----
_sp = importlib.util.spec_from_file_location("p13", HERE / "p13_clean_grade.py")
p13 = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(p13)

# ---- native ROI-width overlapping windows (p21 verbatim) ----
poly = json.loads((OUT / "seam_poly.json").read_text())
roi = np.array(poly["roi"], np.int32)
plate = np.array(poly["plate"], np.int32)
rx0, ry0, rw, rh = cv2.boundingRect(roi)
PW, PH, SX, SY = rw, 20, 7, 7                       # native ROI-width window, overlap

roi_m = np.zeros((IMG_H, IMG_W), np.float64); cv2.fillPoly(roi_m, [roi], 1)
pl_m = np.zeros((IMG_H, IMG_W), np.float64); cv2.fillPoly(pl_m, [plate], 1)
roi_int = cv2.integral(roi_m); pl_int = cv2.integral(pl_m)
bx0, by0, bw, bh = cv2.boundingRect(plate)


def _frac(integ, x, y):
    s = integ[y + PH, x + PW] - integ[y, x + PW] - integ[y + PH, x] + integ[y, x]
    return s / (PW * PH)


SEAM_WIN, PLATE_WIN = [], []
for y in range(by0, by0 + bh - PH + 1, SY):
    for x in range(bx0, bx0 + bw - PW + 1, SX):
        fr, fp = _frac(roi_int, x, y), _frac(pl_int, x, y)
        if fr >= 0.50:
            SEAM_WIN.append((x, y))
        elif fp >= 0.80 and fr <= 0.02:
            PLATE_WIN.append((x, y))
_rng = np.random.RandomState(0)
_cap = max(1, int(1.5 * len(SEAM_WIN)))
if len(PLATE_WIN) > _cap:
    _sel = _rng.choice(len(PLATE_WIN), _cap, replace=False)
    PLATE_WIN = [PLATE_WIN[k] for k in sorted(_sel)]


def patches(bgr, wins):
    return [bgr[y:y + PH, x:x + PW] for (x, y) in wins]      # NATIVE, no resize


def is_clean(bgr):
    s, gl, d = p13.clean_metrics(bgr)
    return s < 0.003 and gl < 0.03 and d < 0.06


# ---------------- models (p21 verbatim) ----------------
class Enc(nn.Module):
    def __init__(s, dim=32):
        super().__init__()
        s.f = nn.Sequential(
            nn.Conv2d(3, 16, 3, 1, 1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten())
        s.head = nn.Linear(64, dim)

    def forward(s, x):
        return s.head(s.f(x))


class EncDeep(nn.Module):
    """Deeper/wider encoder (p29 variant): 6 conv (32→32→64→64→128→128) vs Enc's 3, dim 64.
    Same interface (BN+ReLU, AdaptiveAvgPool2d(1) → size-agnostic for 20×41 and 64×64)."""
    def __init__(s, dim=64):
        super().__init__()
        def blk(i, o):
            return [nn.Conv2d(i, o, 3, 1, 1), nn.BatchNorm2d(o), nn.ReLU()]
        s.f = nn.Sequential(
            *blk(3, 32), *blk(32, 32), nn.MaxPool2d(2),
            *blk(32, 64), *blk(64, 64), nn.MaxPool2d(2),
            *blk(64, 128), *blk(128, 128),
            nn.AdaptiveAvgPool2d(1), nn.Flatten())
        s.head = nn.Linear(128, dim)

    def forward(s, x):
        return s.head(s.f(x))


def illum_norm(x):
    m = x.mean((2, 3), keepdim=True); sd = x.std((2, 3), keepdim=True) + 1e-4
    return (x - m) / sd


# ---------------- losses ----------------
def supcon(z, lbl, temp=0.1):
    """SupCon (p21 verbatim)."""
    z = F.normalize(z, dim=1); sim = z @ z.T / temp
    N = z.shape[0]; eye = torch.eye(N, device=z.device)
    logits = sim - sim.max(1, keepdim=True).values.detach()
    exp = torch.exp(logits) * (1 - eye)
    logp = logits - torch.log(exp.sum(1, keepdim=True) + 1e-9)
    pos = (lbl[:, None] == lbl[None, :]).float() * (1 - eye)
    return -((pos * logp).sum(1) / (pos.sum(1) + 1e-9)).mean()


def rnc(z, lbl, temp=0.1):
    """Rank-N-Contrast (Zha et al., NeurIPS 2023).

    For anchor i and every other sample j, j must be MORE similar to i than every
    k that is AT LEAST AS FAR from i in label space:
        L = (1/N) Σ_i (1/(N-1)) Σ_{j≠i} -log[ exp(s_ij) / Σ_{k≠i: d_ik≥d_ij} exp(s_ik) ].
    sim = cosine (z_iᵀz_j) to match SupCon exactly [INFERRED]; τ=0.1 to match SupCon.
    Stabilized identically to SupCon (detached per-anchor row-max subtraction).
    """
    z = F.normalize(z, dim=1)
    sim = z @ z.T / temp                                     # (N,N)  s_ik over (i,k)
    N = z.shape[0]
    sim = sim - sim.max(1, keepdim=True).values.detach()     # per-anchor row-max (detached)
    d = (lbl[:, None] - lbl[None, :]).abs()                  # (N,N)  label distance
    eye = torch.eye(N, device=z.device, dtype=torch.bool)

    # denom set per (i,j): {k≠i : d_ik ≥ d_ij}. Build (i,j,k) mask; ties (≥) included.
    dik = d.unsqueeze(1)                                     # (N,1,N) broadcast over j
    dij = d.unsqueeze(2)                                     # (N,N,1) broadcast over k
    mask = (dik >= dij) & (~eye).unsqueeze(1)                # (N,N,N), exclude k==i
    exp_sik = torch.exp(sim).unsqueeze(1)                    # (N,1,N)
    denom = (exp_sik * mask).sum(2)                          # (N,N) sum over k
    logp = sim - torch.log(denom + 1e-9)                     # log[ exp(s_ij)/denom ]  (i,j)
    offdiag = ~eye                                           # j != i
    return -((logp * offdiag).sum(1) / offdiag.sum(1)).mean()


def combined_loss(lam=1.0):
    """L_SupCon + λ·L_RNC. λ default 1.0 [INFERRED, tunable]."""
    def _f(z, lbl):
        return supcon(z, lbl) + lam * rnc(z, lbl)
    return _f


# ---------------- multi-session grading (p27): masked ordinal + smooth anchor ----------------
def rnc_masked(z, lbl, sess, temp=0.1):
    """Term 1 — session-masked Rank-N-Contrast.

    Identical to `rnc` except every sum is confined to the anchor's OWN session:
    positives j AND denominator k both require sess==sess_i. No cross-session pair ever
    enters, so pass indices are never assumed comparable across sessions.
    `lbl` = within-session pass index; `sess` = session id (int tensor). τ=0.1 (matches).
    """
    z = F.normalize(z, dim=1)
    sim = z @ z.T / temp                                      # (N,N)
    N = z.shape[0]
    sim = sim - sim.max(1, keepdim=True).values.detach()     # per-anchor row-max (detached)
    d = (lbl[:, None] - lbl[None, :]).abs()                  # (N,N) label distance
    eye = torch.eye(N, device=z.device, dtype=torch.bool)
    same = sess[:, None] == sess[None, :]                    # (N,N) same-session

    dik = d.unsqueeze(1)                                     # (N,1,N) over k
    dij = d.unsqueeze(2)                                     # (N,N,1) over j
    same_ik = same.unsqueeze(1)                             # (N,1,N)  i~k same-session
    mask = (dik >= dij) & (~eye).unsqueeze(1) & same_ik     # (N,N,N) denom set, same-session
    denom = (torch.exp(sim).unsqueeze(1) * mask).sum(2)     # (N,N) sum over k
    logp = sim - torch.log(denom + 1e-9)                    # log[ exp(s_ij)/denom ]
    valid_j = (~eye) & same                                 # positives confined to session
    cnt = valid_j.sum(1)
    ok = cnt > 0                                            # anchors with >=1 same-session partner
    num = (logp * valid_j).sum(1)
    return -(num[ok] / cnt[ok]).mean()


def supcon_masked(z, lbl, sess, temp=0.1):
    """Term-1 ALT — session-masked SupCon (the SupCon analog of `rnc_masked`, for comparison).

    Positives = same (session, pass); contrast set = same-session non-self ONLY (like
    rnc_masked, no cross-session pair enters, so neither Term-1 loss induces cross-session
    repulsion — the anchor is the only cross-session force). Clusters each session's passes
    as classes instead of enforcing their ORDER (SupCon has no ordinal structure).
    """
    z = F.normalize(z, dim=1)
    sim = z @ z.T / temp
    N = z.shape[0]
    eye = torch.eye(N, device=z.device, dtype=torch.bool)
    same_sess = sess[:, None] == sess[None, :]
    sim = sim - sim.max(1, keepdim=True).values.detach()
    cset = (same_sess & ~eye).float()                        # contrast set: same-session, non-self
    logp = sim - torch.log((torch.exp(sim) * cset).sum(1, keepdim=True) + 1e-9)
    pos = (same_sess & (lbl[:, None] == lbl[None, :]) & ~eye).float()
    denom = pos.sum(1); ok = denom > 0
    return -((pos * logp).sum(1)[ok] / denom[ok]).mean()


def uniformity_masked(z, sess, t=2.0):
    """Within-session uniformity (Wang & Isola 2020) — the absolute push-apart RNC lacks.

    L = log mean_{i≠j, same session} exp(−t·‖z_i−z_j‖²). Minimizing spreads each session's
    embeddings uniformly on the sphere, counteracting RNC's cone-collapse. Same-session only,
    to stay consistent with rnc_masked (no cross-session force except the anchor).
    """
    z = F.normalize(z, dim=1)
    sq = 2.0 - 2.0 * (z @ z.T)                               # ‖z_i−z_j‖² on the unit sphere
    N = z.shape[0]
    same = (sess[:, None] == sess[None, :]) & ~torch.eye(N, device=z.device, dtype=torch.bool)
    ex = torch.exp(-t * sq) * same.float()
    return torch.log(ex.sum() / same.sum().clamp(min=1) + 1e-9)


def smooth_anchor(z, terminal):
    """Term 2 (default) — cross-session smooth anchor, centroid attraction.

    Pull terminal patches (from ANY session) toward their shared normalized centroid.
    Pure attraction (centroid detached) so it cannot fight Term 1's within-session order.
    Returns (L_anchor, a_smooth) with a_smooth detached (unit vector) for reuse as readout.
    """
    zt = F.normalize(z, dim=1)[terminal]
    a = F.normalize(zt.mean(0), dim=0)
    L = (1 - zt @ a.detach()).mean()
    return L, a.detach()


def smooth_anchor_supcon(z, sess, terminal, temp=0.1):
    """Term 2 ([INFERRED] alt, behind flag) — SupCon with positive class = 'terminal'.

    Anchors = terminal patches; positives = OTHER terminal patches (any session);
    negatives = every non-terminal in the batch. Pulls terminals together AND pushes them
    off the rough patches (stronger than pure attraction; CAN fight Term 1). Returns
    (L_anchor, a_smooth) so the readout is identical regardless of anchor mode.
    """
    zt_all = F.normalize(z, dim=1)
    sim = zt_all @ zt_all.T / temp
    N = z.shape[0]; eye = torch.eye(N, device=z.device)
    logits = sim - sim.max(1, keepdim=True).values.detach()
    exp = torch.exp(logits) * (1 - eye)
    logp = logits - torch.log(exp.sum(1, keepdim=True) + 1e-9)
    t = terminal.float()
    pos = (t[:, None] * t[None, :]) * (1 - eye)             # both terminal, j != i
    denom = pos.sum(1); anch = denom > 0
    L = -((pos * logp).sum(1)[anch] / denom[anch]).mean()
    a = F.normalize(zt_all[terminal].mean(0), dim=0)
    return L, a.detach()


class SessionStratifiedSampler:
    """Session-stratified batch sampler for the multi-session loss (required — the loss is
    degenerate without it).

    Each batch draws from `sessions_per_batch` sessions (all, if fewer exist), an equal
    quota per session spread across MANY passes (Term 1 needs same-session pairs at varied
    label distance), and force-includes >= `min_terminal` terminal patches from EACH drawn
    session (Term 2 needs terminals from >=2 sessions in the batch). Fresh seeded
    RandomState per epoch -> deterministic / resumable.

    Yields, per batch, a list of (session_index, local_indices:np.ndarray). The caller
    forwards each session's own patch tensor (sessions may have different patch sizes).
    """
    def __init__(self, sessions, batch_size=256, sessions_per_batch=None,
                 min_terminal=8, seed=0):
        # sessions: list of {'P': within-session pass (np int), 'terminal': bool np array}
        self.sessions = sessions
        self.bs = batch_size
        self.n_sessions = len(sessions)
        spb = self.n_sessions if sessions_per_batch is None else sessions_per_batch
        self.spb = max(2, min(spb, self.n_sessions))       # >=2 so a cross-session anchor exists
        self.min_terminal = min_terminal
        self.seed = seed
        self.term_idx = [np.where(s["terminal"])[0] for s in sessions]
        self.passes = [sorted(set(s["P"].tolist())) for s in sessions]
        self.by_pass = [{p: np.where(s["P"] == p)[0] for p in self.passes[i]}
                        for i, s in enumerate(sessions)]
        self.n_batches = max(1, sum(len(s["P"]) for s in sessions) // batch_size)

    def _draw_session(self, si, quota, rng):
        """`quota` local indices spread across passes, with >=min_terminal terminals."""
        passes = self.passes[si]
        # spread across passes: pick a pass uniformly then a random patch of it
        picks = []
        for _ in range(quota):
            p = passes[rng.randint(len(passes))]
            pool = self.by_pass[si][p]
            picks.append(pool[rng.randint(len(pool))])
        picks = np.array(picks, dtype=np.int64)
        # force-include terminal patches (Term 2 guarantee)
        ti = self.term_idx[si]
        if len(ti):
            k = min(self.min_terminal, len(ti), quota)
            ft = rng.choice(ti, k, replace=False)
            picks[:k] = ft
        return picks

    def batches(self, epoch):
        rng = np.random.RandomState(self.seed + epoch)
        for _ in range(self.n_batches):
            if self.spb < self.n_sessions:
                chosen = rng.choice(self.n_sessions, self.spb, replace=False)
            else:
                chosen = np.arange(self.n_sessions)
            quota = self.bs // len(chosen)
            yield [(int(si), self._draw_session(int(si), quota, rng)) for si in chosen]


# ---------------- training + LOPO anchor-distance inference ----------------
def train_perpass(P, X, epochs, loss_fn, bs=256):
    """Generalized p21.supcon_perpass: identical folds/init/optimizer/inference,
    loss is a parameter. Returns {pass q: mean soft-ordinal grade ĝ(q)}."""
    Xt_all = torch.from_numpy(X).to(DEV); preds = {}
    for q in sorted(set(P)):
        tr, te = P != q, P == q
        net = Enc().to(DEV); opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
        Xtr = Xt_all[tr]; ytr = torch.from_numpy(P[tr]).to(DEV); n = int(tr.sum())
        for _ in range(epochs):
            perm = torch.randperm(n, device=DEV); net.train()
            for k in range(0, n, bs):
                idx = perm[k:k + bs]
                if len(idx) < 4: continue
                with torch.autocast(DEV, dtype=torch.bfloat16, enabled=(DEV == "cuda")):
                    z = net(illum_norm(Xtr[idx])); loss = loss_fn(z.float(), ytr[idx])
                opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            Z = F.normalize(net(illum_norm(Xt_all)).float(), dim=1).cpu().numpy()
        trp = sorted(set(P[tr]))
        anc = np.stack([Z[P == c].mean(0) for c in trp]); anc /= (np.linalg.norm(anc, axis=1, keepdims=True) + 1e-9)
        sims = Z[te] @ anc.T; wt = np.exp(sims / 0.1); wt /= wt.sum(1, keepdims=True)
        preds[int(q)] = float((wt @ np.array(trp, np.float32)).mean())
    return preds


def seeded_z(fn, args, seeds):
    """Run per seed, z-score each seed's per-pass curve, return ks, mean_z, std_z, rho,
    and the raw per-seed per-pass preds (p21 verbatim, seeds now a parameter)."""
    per, raw = [], []
    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd)
        d = fn(*args); ks = sorted(d)
        v = np.array([d[k] for k in ks], float)
        raw.append({int(k): float(d[k]) for k in ks})
        per.append((v - v.mean()) / (v.std() + 1e-9))
    Z = np.array(per); ks = np.array(ks)
    mz = Z.mean(0)
    return ks, mz, Z.std(0), float(spearmanr(mz, ks).statistic), raw


# ---------------- data gathering (factored from p21, npz-cached) ----------------
def gather_early(passes=range(6), use_cache=True):
    """Dense clean early-pass patches for seam(ROI) + plate(non-ROI control).
    Returns dict region -> (P:list[int], U:list[str], patch_list). Cached to npz."""
    tag = f"early_p{min(passes)}-{max(passes)}_PW{PW}_PH{PH}_S{SX}x{SY}_ns{len(SEAM_WIN)}_np{len(PLATE_WIN)}"
    cpath = CACHE / f"patches_{tag}.npz"
    if use_cache and cpath.exists():
        z = np.load(cpath, allow_pickle=True)
        out = {}
        for region in ("seam", "plate"):
            out[region] = (list(z[f"{region}_P"]), list(z[f"{region}_U"]), list(z[f"{region}_X"]))
        print(f"[cache] loaded {cpath.name}  seam={len(out['seam'][0])} plate={len(out['plate'][0])}")
        return out
    summ = json.loads((ROOT / "data/processed/02_build_summary.json").read_text())
    sess = {r["pass"]: r["session"] for r in summ}
    early = {"seam": ([], [], []), "plate": ([], [], [])}
    for i in passes:
        st = read_images(ROOT / "rosbags" / sess[f"pass_{i:02d}"], "/cam_watch/color/image_raw")
        nc = 0
        for j in range(len(st.log_t)):
            bgr = cv2.cvtColor(st.images[j], cv2.COLOR_RGB2BGR)
            if not is_clean(bgr): continue
            nc += 1; uid = f"{i}_{j}"
            for region, wins in (("seam", SEAM_WIN), ("plate", PLATE_WIN)):
                for pch in patches(bgr, wins):
                    early[region][0].append(i); early[region][1].append(uid); early[region][2].append(pch)
        print(f"pass_{i:02d}: {nc} clean frames")
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cpath,
        seam_P=np.array(early["seam"][0]), seam_U=np.array(early["seam"][1]),
        seam_X=np.stack(early["seam"][2]),
        plate_P=np.array(early["plate"][0]), plate_U=np.array(early["plate"][1]),
        plate_X=np.stack(early["plate"][2]))
    print(f"[cache] wrote {cpath.name}")
    return early


def arr(d, region, keep=None):
    """p21 verbatim: stack region patches to (N,3,H,W) float in [0,1]."""
    P = np.array(d[region][0]); U = np.array(d[region][1])
    X = (np.stack(d[region][2]).astype(np.float32) / 255).transpose(0, 3, 1, 2)
    if keep is not None:
        m = np.isin(P, list(keep)); P, U, X = P[m], U[m], X[m]
    return P, U, X
