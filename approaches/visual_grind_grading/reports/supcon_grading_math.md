# Supervised-Contrastive (SupCon) grading — mathematical description

How we grade a workpiece patch's cumulative grinding with supervised contrastive
learning + anchor-distance inference. As implemented in `p18_supcon_early.py` and
`p21_native_overlap.py`. Grade = ordinal rank (how much ground), not calibrated microns.

---

## 1. Data & notation

- Patches indexed $i$. Each patch has a **pass label** $y_i \in \{0,\dots,K-1\}$
  (pass $0$ = least ground … pass $K-1$ = most ground). In this dataset pass $\equiv$
  session $\equiv$ grinding level (1:1) — the confound; the math below is generic.
- A patch is a native (un-reshaped) ROI-width crop $x_i \in \mathbb{R}^{3\times H\times W}$
  (RGB, $[0,1]$), selected if $\ge 50\%$ of its area lies in the ROI polygon.

## 2. Per-patch illumination normalization

Per-channel z-score over the spatial dims (removes patch brightness/exposure):

$$
\tilde{x}_{i,c} = \frac{x_{i,c}-\mu_{i,c}}{\sigma_{i,c}+\varepsilon},\qquad
\mu_{i,c}=\frac{1}{HW}\sum_{h,w} x_{i,c,h,w},\quad
\sigma_{i,c}=\sqrt{\tfrac{1}{HW}\sum_{h,w}(x_{i,c,h,w}-\mu_{i,c})^2},
$$

$c\in\{R,G,B\}$, $\varepsilon=10^{-4}$.

## 3. Encoder → unit-sphere embedding

$f_\theta$ is a small CNN (3× [Conv$3{\times}3$→BN→ReLU], two MaxPool, then
`AdaptiveAvgPool2d(1)` so variable $H\times W$ is accepted) → 64-d, then a linear head
to dimension $d=32$. Embeddings are $L_2$-normalized onto the unit hypersphere:

$$
u_i = f_\theta(\tilde{x}_i)\in\mathbb{R}^{d},\qquad
z_i = \frac{u_i}{\lVert u_i\rVert_2}\in\mathcal{S}^{d-1}.
$$

## 4. Supervised contrastive loss (Khosla et al., $L^{sup}_{out}$ form)

For a minibatch $B$, cosine similarity scaled by temperature $\tau=0.1$:

$$
s_{ij}=\frac{z_i^\top z_j}{\tau}.
$$

For anchor $i$: all-others $A(i)=B\setminus\{i\}$, positives (same pass)
$P(i)=\{j\in A(i): y_j=y_i\}$. The loss pulls same-pass patches together, pushes the
rest apart:

$$
\mathcal{L}_{\text{SupCon}}
=\frac{1}{|B|}\sum_{i\in B}\frac{-1}{|P(i)|}
\sum_{p\in P(i)}
\log\frac{\exp(s_{ip})}{\sum_{a\in A(i)}\exp(s_{ia})}.
$$

**Numerically stabilized form actually computed** (row-max subtraction, self-masking
$a\neq i$). With $m_i=\max_{a\in A(i)} s_{ia}$ (detached) and
$s'_{ij}=s_{ij}-m_i$:

$$
\log p_{ij}=s'_{ij}-\log\!\!\sum_{a\in A(i)}\exp(s'_{ia}),\qquad
\mathcal{L}=-\frac{1}{|B|}\sum_{i\in B}\frac{1}{|P(i)|}\sum_{p\in P(i)}\log p_{ip}.
$$

Optimizer: Adam, lr $10^{-3}$, weight decay $10^{-4}$, batch $256$, $\sim$50–70 epochs,
bf16 autocast on GPU.

## 5. Training split — leave-one-pass-out (LOPO)

For each held-out pass $q$, train a fresh encoder $f_{\theta^{(q)}}$ on **only** the
patches with $y_i\neq q$:

$$
\theta^{(q)}=\arg\min_\theta\ \mathcal{L}_{\text{SupCon}}\big(\{(x_i,y_i):y_i\neq q\}\big).
$$

The held-out pass is never seen in training — honest generalization test (no within-
session patch leakage).

## 6. Grading inference — anchor distance (soft ordinal)

Using $f_{\theta^{(q)}}$, embed everything ($z_i$, normalized). For each **training**
pass $c\neq q$ build a class **anchor** = renormalized mean embedding:

$$
a_c=\frac{\bar u_c}{\lVert \bar u_c\rVert_2},\qquad
\bar u_c=\frac{1}{|S_c|}\sum_{i\in S_c} z_i,\quad S_c=\{i:y_i=c\}.
$$

A patch's grade = how its embedding distributes over the ordered anchors. Cosine
similarity $\sigma_{ic}=z_i^\top a_c$, softmax weights (temp $\tau'=0.1$), then the
expected anchor pass index:

$$
w_{ic}=\frac{\exp(\sigma_{ic}/\tau')}{\sum_{c'}\exp(\sigma_{ic'}/\tau')},\qquad
\boxed{\ \hat{g}_i=\sum_{c\neq q} w_{ic}\,c\ }
$$

$\hat g_i$ is the predicted cumulative-grinding rank: near anchors of low passes ⇒ low
grade, near high passes ⇒ high grade. Per-pass prediction averages held-out patches:

$$
\hat{g}(q)=\frac{1}{|S_q|}\sum_{i\in S_q}\hat{g}_i.
$$

Looping over all $q$ yields one $\hat g(q)$ per pass.

## 7. Metric

Spearman rank correlation between predicted grade and true pass over the $K$ passes:

$$
\rho=1-\frac{6\sum_{q} d_q^2}{K(K^2-1)},\qquad d_q=\operatorname{rank}\hat g(q)-\operatorname{rank} q .
$$

$|\rho|=1$ ⇒ perfect monotone grading. Reported as mean over random seeds; for plots
each seed's $\{\hat g(q)\}$ is z-scored across passes (rank-invariant, common axis).

## 8. Confound control & decision rule

The identical pipeline (§2–7) is run on **non-ROI control** patches (flat plate, same
session/light, not the seam target). Decision:

$$
\text{grinding signal real} \iff |\rho_{\text{ROI}}|\ \text{significant} \ \textbf{and}\ |\rho_{\text{ROI}}|>|\rho_{\text{non-ROI}}|.
$$

Observed (early passes 0–5): $|\rho_{\text{ROI}}|\approx0.89$ but
$|\rho_{\text{non-ROI}}|\approx0.94$ — the non-target control orders the passes at least
as well, so the embedding encodes **per-session appearance** (exposure/WB), not ROI
grinding. With one session per grinding level, $y$ is simultaneously the grinding label
and the session id, so SupCon's same-pass-together objective is also a same-session
detector; the two are mathematically inseparable on this data.
