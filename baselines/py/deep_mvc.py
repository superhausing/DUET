"""Deep contrastive multi-view clustering baselines (faithful PyTorch copies of the official training code).

  mflvc  : MFLVC, Xu et al., "Multi-level Feature Learning for Contrastive Multi-view Clustering", CVPR 2022
           github.com/SubmissionsIn/MFLVC @ e13ded7a540bcd3c01800bb438ec06b1a3906b90 (train.py, network.py, loss.py, metric.py)
  gcfagg : GCFAggMVC, Yan et al., "GCFAgg: Global and Cross-view Feature Aggregation for Multi-view Clustering", CVPR 2023
           github.com/Galaxy922/GCFAggMVC @ a0e68cc7448914d8e664a5619344c8283f648958
  scmvc  : SCMVC, Wu et al., "Self-Weighted Contrastive Fusion for Deep Multi-View Clustering", IEEE TMM 2024
           github.com/SongwuJob/SCMVC @ 26963adc4964fb1cc6277fea8d6cfb5152989d37

The downloaded code is NOT imported (untrusted); the network / loss / training loops below are line-by-line copies.
Deviations from the official scripts (all label-free, documented in NEW_BASELINES.md):
  * data: every view min-max scaled to [0, 1] per feature (MinMaxScaler, as the official loaders do for Caltech/CCV),
    float32; n x n graph views are used as feature rows.
  * batch_size = min(256, n) (official 256 with drop_last=True gives zero batches when n < 256).
  * mini-batches: torch.randperm per epoch with drop_last (= DataLoader(shuffle=True, drop_last=True)).
  * seeds: setup_seed(seed) as in the official code (torch, numpy, random), sklearn KMeans random_state = seed.
  * SCMVC: the official script keeps the epoch with the best ACC w.r.t. ground truth; we use the LAST epoch.
  * GCFAgg: the official code requires patching torch's TransformerEncoderLayer to also return the attention
    matrix S ("Obtain -S.docx"); here the same layer forward (post-norm, dropout 0.1, relu) is written out and
    returns the head-averaged attention weights (nhead = 1).
  * MFLVC fine-tuning: the per-sample python `match` loop is vectorised (same mapping); for n > 12000 the
    full-batch cross-entropy step is computed with exact gradient accumulation over chunks (identical gradient).
  * per-dataset epoch overrides in the official scripts exist only for their own datasets; we use the argparse
    defaults (MFLVC con_epochs 50, tune 50; GCFAgg fine_tune 100; SCMVC con 50).
"""
import os
WS = os.environ.get("DUET_WORKSPACE", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."]*2)))
import argparse, copy, json, os, sys, time, random
os.environ.setdefault("OMP_NUM_THREADS", "4"); os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, os.path.join(WS, "baselines", "legacy")); sys.path.insert(0, (WS + "/baselines/py"))
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.functional import normalize
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler
from scipy.optimize import linear_sum_assignment
import data, common

DEV = torch.device("cuda")
TMP = os.path.join(WS, "cache", "tmp") + "/deep"
O_SEED = 5489
LIMIT = 900.0  # protocol time-box: one run > 15 min -> skip pair


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


# ------------------------------------------------------------------ shared AE (identical in the three repos)
class Encoder(nn.Module):
    def __init__(self, input_dim, feature_dim):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_dim, 500), nn.ReLU(), nn.Linear(500, 500), nn.ReLU(),
                                     nn.Linear(500, 2000), nn.ReLU(), nn.Linear(2000, feature_dim))

    def forward(self, x):
        return self.encoder(x)


class Decoder(nn.Module):
    def __init__(self, input_dim, feature_dim):
        super().__init__()
        self.decoder = nn.Sequential(nn.Linear(feature_dim, 2000), nn.ReLU(), nn.Linear(2000, 500), nn.ReLU(),
                                     nn.Linear(500, 500), nn.ReLU(), nn.Linear(500, input_dim))

    def forward(self, x):
        return self.decoder(x)


def mask_correlated_samples(N):
    mask = torch.ones((N, N))
    mask = mask.fill_diagonal_(0)
    for i in range(N // 2):
        mask[i, N // 2 + i] = 0
        mask[N // 2 + i, i] = 0
    return mask.bool()


# ------------------------------------------------------------------ MFLVC
class MFLVCNet(nn.Module):
    def __init__(self, view, input_size, feature_dim, high_feature_dim, class_num):
        super().__init__()
        self.encoders = nn.ModuleList([Encoder(input_size[v], feature_dim) for v in range(view)])
        self.decoders = nn.ModuleList([Decoder(input_size[v], feature_dim) for v in range(view)])
        self.feature_contrastive_module = nn.Sequential(nn.Linear(feature_dim, high_feature_dim))
        self.label_contrastive_module = nn.Sequential(nn.Linear(feature_dim, class_num), nn.Softmax(dim=1))
        self.view = view

    def forward(self, xs):
        hs, qs, xrs, zs = [], [], [], []
        for v in range(self.view):
            z = self.encoders[v](xs[v])
            hs.append(normalize(self.feature_contrastive_module(z), dim=1))
            qs.append(self.label_contrastive_module(z))
            xrs.append(self.decoders[v](z))
            zs.append(z)
        return hs, qs, xrs, zs

    def forward_cluster(self, xs):
        qs = [self.label_contrastive_module(self.encoders[v](xs[v])) for v in range(self.view)]
        return qs


class MFLVCLoss(nn.Module):
    def __init__(self, batch_size, class_num, temperature_f, temperature_l):
        super().__init__()
        self.batch_size = batch_size; self.class_num = class_num
        self.temperature_f = temperature_f; self.temperature_l = temperature_l
        self.similarity = nn.CosineSimilarity(dim=2)
        self.criterion = nn.CrossEntropyLoss(reduction="sum")
        self.mask_f = mask_correlated_samples(2 * batch_size).to(DEV)
        self.mask_l = mask_correlated_samples(2 * class_num).to(DEV)

    def forward_feature(self, h_i, h_j):
        N = 2 * self.batch_size
        h = torch.cat((h_i, h_j), dim=0)
        sim = torch.matmul(h, h.T) / self.temperature_f
        sim_i_j = torch.diag(sim, self.batch_size)
        sim_j_i = torch.diag(sim, -self.batch_size)
        positive_samples = torch.cat((sim_i_j, sim_j_i), dim=0).reshape(N, 1)
        negative_samples = sim[self.mask_f].reshape(N, -1)
        labels = torch.zeros(N, device=DEV).long()
        logits = torch.cat((positive_samples, negative_samples), dim=1)
        return self.criterion(logits, labels) / N

    def forward_label(self, q_i, q_j):
        p_i = q_i.sum(0).view(-1); p_i = p_i / p_i.sum()  # official: in-place /=
        ne_i = np.log(p_i.size(0)) + (p_i * torch.log(p_i)).sum()
        p_j = q_j.sum(0).view(-1); p_j = p_j / p_j.sum()
        ne_j = np.log(p_j.size(0)) + (p_j * torch.log(p_j)).sum()
        entropy = ne_i + ne_j
        q_i = q_i.t(); q_j = q_j.t()
        N = 2 * self.class_num
        q = torch.cat((q_i, q_j), dim=0)
        sim = self.similarity(q.unsqueeze(1), q.unsqueeze(0)) / self.temperature_l
        sim_i_j = torch.diag(sim, self.class_num)
        sim_j_i = torch.diag(sim, -self.class_num)
        positive_clusters = torch.cat((sim_i_j, sim_j_i), dim=0).reshape(N, 1)
        negative_clusters = sim[self.mask_l].reshape(N, -1)
        labels = torch.zeros(N, device=DEV).long()
        logits = torch.cat((positive_clusters, negative_clusters), dim=1)
        return self.criterion(logits, labels) / N + entropy


def match_vec(p, q):
    """official MFLVC match(y_true=p, y_pred=q): Hungarian on the contingency, then new_y[i] = row_ind[j] where
    col_ind[j] == p[i] (vectorised, identical result)."""
    p = p.astype(np.int64); q = q.astype(np.int64)
    D = max(q.max(), p.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    np.add.at(w, (q, p), 1)
    row_ind, col_ind = linear_sum_assignment(w.max() - w)
    inv = np.zeros(D, dtype=np.int64)
    inv[col_ind] = row_ind
    return torch.from_numpy(inv[p]).long().to(DEV)


# ------------------------------------------------------------------ GCFAgg
class GCFAggNet(nn.Module):
    def __init__(self, view, input_size, low_feature_dim, high_feature_dim):
        super().__init__()
        self.encoders = nn.ModuleList([Encoder(input_size[v], low_feature_dim) for v in range(view)])
        self.decoders = nn.ModuleList([Decoder(input_size[v], low_feature_dim) for v in range(view)])
        self.Specific_view = nn.Sequential(nn.Linear(low_feature_dim, high_feature_dim))
        self.Common_view = nn.Sequential(nn.Linear(low_feature_dim * view, high_feature_dim))
        self.view = view
        self.TransformerEncoderLayer = nn.TransformerEncoderLayer(d_model=low_feature_dim * view, nhead=1,
                                                                  dim_feedforward=256)

    def forward(self, xs):
        xrs, zs, hs = [], [], []
        for v in range(self.view):
            z = self.encoders[v](xs[v])
            hs.append(normalize(self.Specific_view(z), dim=1))
            zs.append(z)
            xrs.append(self.decoders[v](z))
        return xrs, zs, hs

    def tel_with_S(self, x):
        """TransformerEncoderLayer.forward (norm_first=False) on an unbatched (L, E) input, returning the
        attention weights as in the authors' patched torch (need_weights=True, averaged over the 1 head)."""
        L_ = self.TransformerEncoderLayer
        sa, S = L_.self_attn(x, x, x, need_weights=True, average_attn_weights=True)
        x = L_.norm1(x + L_.dropout1(sa))
        x = L_.norm2(x + L_._ff_block(x))
        return x, S

    def GCFAgg(self, xs):
        zs = [self.encoders[v](xs[v]) for v in range(self.view)]
        commonz = torch.cat(zs, 1)
        commonz, S = self.tel_with_S(commonz)
        commonz = normalize(self.Common_view(commonz), dim=1)
        return commonz, S


class GCFAggLoss(nn.Module):
    def __init__(self, batch_size, temperature_f):
        super().__init__()
        self.batch_size = batch_size; self.temperature_f = temperature_f
        self.criterion = nn.CrossEntropyLoss(reduction="sum")
        self.mask = mask_correlated_samples(2 * batch_size).to(DEV)

    def Structure_guided_Contrastive_Loss(self, h_i, h_j, S):
        S_1 = S.repeat(2, 2)
        all_one = torch.ones(self.batch_size * 2, self.batch_size * 2, device=DEV)
        S_2 = all_one - S_1
        N = 2 * self.batch_size
        h = torch.cat((h_i, h_j), dim=0)
        sim = torch.matmul(h, h.T) / self.temperature_f
        sim1 = torch.multiply(sim, S_2)
        sim_i_j = torch.diag(sim, self.batch_size)
        sim_j_i = torch.diag(sim, -self.batch_size)
        positive_samples = torch.cat((sim_i_j, sim_j_i), dim=0).reshape(N, 1)
        negative_samples = sim1[self.mask].reshape(N, -1)
        labels = torch.zeros(N, device=DEV).long()
        logits = torch.cat((positive_samples, negative_samples), dim=1)
        return self.criterion(logits, labels) / N


# ------------------------------------------------------------------ SCMVC
class SCMVCNet(nn.Module):
    def __init__(self, view, input_size, feature_dim, high_feature_dim):
        super().__init__()
        self.view = view
        self.encoders = nn.ModuleList([Encoder(input_size[v], feature_dim) for v in range(view)])
        self.decoders = nn.ModuleList([Decoder(input_size[v], feature_dim) for v in range(view)])
        self.feature_fusion_module = nn.Sequential(nn.Linear(self.view * feature_dim, 256), nn.ReLU(),
                                                   nn.Linear(256, high_feature_dim))
        self.common_information_module = nn.Sequential(nn.Linear(feature_dim, high_feature_dim))

    def feature_fusion(self, zs, zs_gradient):
        inp = torch.cat(zs, dim=1) if zs_gradient else torch.cat(zs, dim=1).detach()
        return normalize(self.feature_fusion_module(inp), dim=1)

    def forward(self, xs, zs_gradient=True):
        rs, xrs, zs = [], [], []
        for v in range(self.view):
            z = self.encoders[v](xs[v])
            xrs.append(self.decoders[v](z))
            rs.append(normalize(self.common_information_module(z), dim=1))
            zs.append(z)
        H = self.feature_fusion(zs, zs_gradient)
        return xrs, zs, rs, H


class SCMVCLoss(nn.Module):
    def __init__(self, batch_size, temperature):
        super().__init__()
        self.batch_size = batch_size; self.temperature = temperature
        self.mask = torch.ones((batch_size, batch_size), device=DEV).fill_diagonal_(0).bool()

    def forward(self, h_i, h_j, weight=None):
        N = self.batch_size
        similarity_matrix = torch.matmul(h_i, h_j.T) / self.temperature
        positives = torch.diag(similarity_matrix)
        nominator = torch.exp(positives)
        denominator = self.mask * torch.exp(similarity_matrix)
        loss_partial = -torch.log(nominator / torch.sum(denominator, dim=1))
        loss = torch.sum(loss_partial) / N
        return weight * loss if weight is not None else loss


def compute_view_value(rs, H, view):
    N = H.shape[0]
    w = []
    global_sim = torch.matmul(H, H.t())
    for v in range(view):
        view_sim = torch.matmul(rs[v], rs[v].t())
        related_sim = torch.matmul(rs[v], H.t())
        w_v = (torch.sum(view_sim) + torch.sum(global_sim) - 2 * torch.sum(related_sim)) / (N * N)
        w.append(torch.exp(-w_v))
    w = torch.stack(w)
    w = w / torch.sum(w)
    return w.squeeze()


# ------------------------------------------------------------------ training
DEFAULTS = {
    "mflvc": dict(batch_size=256, temperature_f=0.5, temperature_l=1.0, learning_rate=0.0003, weight_decay=0.0,
                  mse_epochs=200, con_epochs=50, tune_epochs=50, feature_dim=512, high_feature_dim=128),
    "gcfagg": dict(batch_size=256, temperature_f=0.5, learning_rate=0.0003, weight_decay=0.0, rec_epochs=200,
                   fine_tune_epochs=100, low_feature_dim=512, high_feature_dim=128),
    "scmvc": dict(batch_size=256, learning_rate=0.0003, weight_decay=0.0, pre_epochs=200, con_epochs=50,
                  feature_dim=64, high_feature_dim=20, temperature=1),
}


def batches(n, bs, gen):
    perm = torch.randperm(n, generator=gen)
    for b in range(n // bs):
        yield perm[b * bs:(b + 1) * bs].to(DEV)


DIVERGED = []  # training blew up (non-finite embeddings): recorded, embedding set to 0 -> degenerate partition


def kmeans100(Z, k, seed):
    if not np.isfinite(Z).all():
        DIVERGED.append(seed)
        print(f"  [warn] non-finite embedding (training diverged), seed={seed}: NaN/Inf -> 0", flush=True)
        Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)
    return KMeans(n_clusters=k, n_init=100, random_state=seed).fit_predict(Z)


def run_mflvc(Xs, k, seed, a):
    n = Xs[0].shape[0]; V = len(Xs); bs = min(a["batch_size"], n)
    setup_seed(seed); gen = torch.Generator().manual_seed(seed)
    model = MFLVCNet(V, [X.shape[1] for X in Xs], a["feature_dim"], a["high_feature_dim"], k).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=a["learning_rate"], weight_decay=a["weight_decay"])
    crit = MFLVCLoss(bs, k, a["temperature_f"], a["temperature_l"])
    mse = nn.MSELoss()
    for ep in range(a["mse_epochs"]):
        for idx in batches(n, bs, gen):
            xs = [X[idx] for X in Xs]
            opt.zero_grad()
            _, _, xrs, _ = model(xs)
            sum(mse(xs[v], xrs[v]) for v in range(V)).backward()
            opt.step()
    for ep in range(a["con_epochs"]):
        for idx in batches(n, bs, gen):
            xs = [X[idx] for X in Xs]
            opt.zero_grad()
            hs, qs, xrs, _ = model(xs)
            ll = []
            for v in range(V):
                for w in range(v + 1, V):
                    ll.append(crit.forward_feature(hs[v], hs[w]))
                    ll.append(crit.forward_label(qs[v], qs[w]))
                ll.append(mse(xs[v], xrs[v]))
            sum(ll).backward()
            opt.step()
        e = ep + 1
        if a.get("snap_out") is not None and e in a["snaps"] and e != a["con_epochs"]:
            # branch: fine-tune a copy (model + Adam state) from this con epoch; the main run continues untouched
            m2 = copy.deepcopy(model)
            o2 = torch.optim.Adam(m2.parameters(), lr=a["learning_rate"], weight_decay=a["weight_decay"])
            o2.load_state_dict(opt.state_dict())
            a["snap_out"][e] = _mflvc_finish(m2, o2, Xs, k, seed, a)[0]
            del m2, o2
    res = _mflvc_finish(model, opt, Xs, k, seed, a)
    if a.get("snap_out") is not None:
        a["snap_out"][a["con_epochs"]] = res[0]
    return res


def _mflvc_finish(model, opt, Xs, k, seed, a):
    n = Xs[0].shape[0]; V = len(Xs)
    # make_pseudo_label: KMeans(n_init=100) on min-max scaled high-level features of every view
    model.eval()
    with torch.no_grad():
        hs = [torch.cat([model(xs_c)[0][v] for xs_c in chunks(Xs)], 0) for v in range(V)] if n > 12000 else model(Xs)[0]
    pseudo = []
    for v in range(V):
        h = MinMaxScaler().fit_transform(hs[v].cpu().numpy())
        pseudo.append(kmeans100(h, k, seed))
    model.train()  # (no dropout / bn: train/eval identical)
    ce = nn.CrossEntropyLoss()
    for ep in range(a["tune_epochs"]):
        opt.zero_grad()
        if n <= 12000:
            qs = model.forward_cluster(Xs)
            ll = []
            for v in range(V):
                p_hat = match_vec(pseudo[v], torch.argmax(qs[v].detach(), 1).cpu().numpy())
                ll.append(ce(qs[v], p_hat))
            sum(ll).backward()
        else:  # exact gradient accumulation of the full-batch step
            with torch.no_grad():
                qa = [torch.cat([model.forward_cluster(xs_c)[v] for xs_c in chunks(Xs)], 0) for v in range(V)]
            p_hats = [match_vec(pseudo[v], torch.argmax(qa[v], 1).cpu().numpy()) for v in range(V)]
            del qa
            for sl, xs_c in zip(chunk_slices(n), chunks(Xs)):
                qs = model.forward_cluster(xs_c)
                (sum(ce(qs[v], p_hats[v][sl]) for v in range(V)) * ((sl.stop - sl.start) / n)).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        q = torch.cat([sum(model.forward_cluster(xs_c)) / V for xs_c in chunks(Xs, 256)], 0)  # metric.inference
    q = q.cpu().numpy()
    return q.argmax(1), q


def chunk_slices(n, c=8192):
    return [slice(i, min(n, i + c)) for i in range(0, n, c)]


def chunks(Xs, c=8192):
    n = Xs[0].shape[0]
    for sl in chunk_slices(n, c):
        yield [X[sl] for X in Xs]


def run_gcfagg(Xs, k, seed, a):
    n = Xs[0].shape[0]; V = len(Xs); bs = min(a["batch_size"], n)
    setup_seed(seed); gen = torch.Generator().manual_seed(seed)
    model = GCFAggNet(V, [X.shape[1] for X in Xs], a["low_feature_dim"], a["high_feature_dim"]).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=a["learning_rate"], weight_decay=a["weight_decay"])
    crit = GCFAggLoss(bs, a["temperature_f"])
    mse = nn.MSELoss()
    for ep in range(a["rec_epochs"]):
        for idx in batches(n, bs, gen):
            xs = [X[idx] for X in Xs]
            opt.zero_grad()
            xrs, _, _ = model(xs)
            sum(mse(xs[v], xrs[v]) for v in range(V)).backward()
            opt.step()
    for ep in range(a["fine_tune_epochs"]):
        for idx in batches(n, bs, gen):
            xs = [X[idx] for X in Xs]
            opt.zero_grad()
            xrs, _, hs = model(xs)
            commonz, S = model.GCFAgg(xs)
            ll = []
            for v in range(V):
                ll.append(crit.Structure_guided_Contrastive_Loss(hs[v], commonz, S))
                ll.append(mse(xs[v], xrs[v]))
            sum(ll).backward()
            opt.step()
        if a.get("snap_out") is not None and (ep + 1) in a["snaps"] and (ep + 1) != a["fine_tune_epochs"]:
            model.eval()  # eval mode: no dropout, no RNG use -> the main run is unchanged
            with torch.no_grad():
                Zs_ = torch.cat([model.GCFAgg(xs_c)[0] for xs_c in chunks(Xs, 256)], 0).cpu().numpy()
            a["snap_out"][ep + 1] = kmeans100(Zs_, k, seed)
            model.train()
    model.eval()  # metric.inference: batches of 256, shuffle=False
    with torch.no_grad():
        Z = torch.cat([model.GCFAgg(xs_c)[0] for xs_c in chunks(Xs, 256)], 0).cpu().numpy()
    lab = kmeans100(Z, k, seed)
    if a.get("snap_out") is not None:
        a["snap_out"][a["fine_tune_epochs"]] = lab
    return lab, None


def run_scmvc(Xs, k, seed, a):
    n = Xs[0].shape[0]; V = len(Xs); bs = min(a["batch_size"], n)
    setup_seed(seed); gen = torch.Generator().manual_seed(seed)
    model = SCMVCNet(V, [X.shape[1] for X in Xs], a["feature_dim"], a["high_feature_dim"]).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=a["learning_rate"], weight_decay=a["weight_decay"])
    closs = SCMVCLoss(bs, a["temperature"])
    mse = nn.MSELoss()
    for ep in range(a["pre_epochs"]):
        for idx in batches(n, bs, gen):
            xs = [X[idx] for X in Xs]
            opt.zero_grad()
            xrs, _, _, _ = model(xs)
            sum(mse(xs[v], xrs[v]) for v in range(V)).backward()
            opt.step()
    for ep in range(a["con_epochs"]):
        for idx in batches(n, bs, gen):
            xs = [X[idx] for X in Xs]
            opt.zero_grad()
            xrs, zs, rs, H = model(xs)
            with torch.no_grad():
                w = compute_view_value(rs, H, V)
            w = w.reshape(-1)
            ll = []
            for v in range(V):
                ll.append(closs(H, rs[v], w[v]))
                ll.append(mse(xs[v], xrs[v]))
            sum(ll).backward()
            opt.step()
        if a.get("snap_out") is not None and (ep + 1) in a["snaps"] and (ep + 1) != a["con_epochs"]:
            model.eval()
            with torch.no_grad():
                Hs_ = torch.cat([model(xs_c)[3] for xs_c in chunks(Xs)], 0).cpu().numpy()
            a["snap_out"][ep + 1] = kmeans100(Hs_, k, seed)
            model.train()
        if a.get("epoch_cb") is not None:  # calibration only: paper protocol keeps the best-ACC epoch
            model.eval()
            with torch.no_grad():
                Hc = torch.cat([model(xs_c)[3] for xs_c in chunks(Xs)], 0).cpu().numpy()
            a["epoch_cb"](ep, kmeans100(Hc, k, seed))
            model.train()
    model.eval()  # metric.valid: full batch, KMeans(n_init=100) on the global features H (last epoch)
    with torch.no_grad():
        H = torch.cat([model(xs_c)[3] for xs_c in chunks(Xs)], 0).cpu().numpy()
    lab = kmeans100(H, k, seed)
    if a.get("snap_out") is not None:
        a["snap_out"][a["con_epochs"]] = lab
    return lab, None


RUN = {"mflvc": run_mflvc, "gcfagg": run_gcfagg, "scmvc": run_scmvc}


def prep(Xs_np, scale="minmax"):
    """scale: 'minmax' (per-feature MinMaxScaler on every view) | 'raw' (float32 as loaded, as the official
    loaders do for BDGP / MNIST-USPS / Fashion / Prokaryotic / Cifar / Hdigit)."""
    if scale == "raw":
        return [torch.as_tensor(X.astype(np.float32), device=DEV) for X in Xs_np]
    return [torch.as_tensor(MinMaxScaler().fit_transform(X.astype(np.float64)).astype(np.float32), device=DEV)
            for X in Xs_np]


def acc(y, p):
    k = max(y.max(), p.max()) + 1
    w = np.zeros((k, k), dtype=np.int64); np.add.at(w, (p, y), 1)
    r, c = linear_sum_assignment(-w)
    return w[r, c].sum() / len(y)


EPOCH_KEY = {"mflvc": "con_epochs", "gcfagg": "fine_tune_epochs", "scmvc": "con_epochs"}
# protocol-O epoch grid = the per-dataset values used in each official train.py (argparse default included)
EPOCH_GRID = {"mflvc": [10, 50, 100], "gcfagg": [10, 50, 100, 150, 200], "scmvc": [10, 20, 50, 100]}
SCALES = ["raw", "minmax"]  # official loaders: raw (BDGP, MNIST-USPS, Fashion, Hdigit, Cifar, Prokaryotic) | min-max (Caltech, CCV-STIP)
TMP2 = os.path.join(WS, "cache", "tmp") + "/deep_v2"


def configs_of(method):
    return [dict(scale=sc, **{EPOCH_KEY[method]: e}) for sc in SCALES for e in EPOCH_GRID[method]]


def default_cfg(method):
    return dict(scale="raw", **{EPOCH_KEY[method]: DEFAULTS[method][EPOCH_KEY[method]]})


def run_cached(method, name, tag, fn):
    """fn() -> dict of arrays; cached per run under TMP2."""
    f = f"{TMP2}/{method}/{name}_{tag}.npz"
    if os.path.exists(f):
        z = np.load(f); return {k_: z[k_] for k_ in z.files}
    out = fn()
    os.makedirs(os.path.dirname(f), exist_ok=True)
    np.savez(f, **out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=list(RUN))
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, default=10)
    args = ap.parse_args()
    torch.set_num_threads(4)
    M = args.method
    skipfile = f"{TMP2}/skipped.tsv"
    os.makedirs(TMP2, exist_ok=True)
    C = configs_of(M); dflt = default_cfg(M); ek = EPOCH_KEY[M]
    for name in args.data:
        common.check_dev(name)
        fnL = f"{common.CACHE}/{M}/{name}.npz"
        if os.path.exists(fnL) and os.path.exists(fnL.replace(".npz", "_O.npz")):
            print("skip (done)", fnL); continue
        if os.path.exists(skipfile) and any(l.split("\t")[:2] == [M, name] for l in open(skipfile)):
            print("skip (time-box)", name); continue
        Xs_np, y = data.load(name)
        k = int(y.max()) + 1; n = len(y)
        try:
            # ---- protocol L: raw features, default epochs, seeds 0..S-1
            Xs = prep(Xs_np, "raw")
            resL = []
            for s in range(args.seeds):
                def fL(s=s):
                    torch.cuda.synchronize(); t0 = time.time()
                    lab, U = RUN[M](Xs, k, s, dict(DEFAULTS[M]))
                    torch.cuda.synchronize()
                    out = dict(lab=lab.astype(np.int16), t=np.float64(time.time() - t0))
                    if U is not None:
                        out["U"] = U.astype(np.float16)
                    return out
                r = run_cached(M, name, f"L_s{s}", fL)
                print(f"[{M}] {name} L seed={s} {float(r['t']):.1f}s acc={acc(y, r['lab'].astype(np.int64)):.4f}", flush=True)
                if float(r["t"]) > LIMIT:
                    raise TimeoutError(f"L run {float(r['t']):.0f}s")
                resL.append(r)
                torch.cuda.empty_cache()
            # ---- protocol O: seed 5489, grid scale x epochs (one run per scale, snapshots at the grid epochs)
            LO = np.zeros((1, len(C), n), dtype=np.int16); TO = np.zeros((1, len(C)))
            for sc in SCALES:
                Xs = prep(Xs_np, sc)
                def fO(sc=sc):
                    a = dict(DEFAULTS[M]); a[ek] = max(EPOCH_GRID[M]); a["snaps"] = EPOCH_GRID[M]; a["snap_out"] = {}
                    torch.cuda.synchronize(); t0 = time.time()
                    RUN[M](Xs, k, O_SEED, a)
                    torch.cuda.synchronize()
                    return dict(epochs=np.array(sorted(a["snap_out"])), labs=np.stack([a["snap_out"][e] for e in sorted(a["snap_out"])]).astype(np.int16),
                                t=np.float64(time.time() - t0))
                r = run_cached(M, name, f"O_{sc}", fO)
                for e, lab in zip(r["epochs"], r["labs"]):
                    ci = C.index(dict(scale=sc, **{ek: int(e)}))
                    LO[0, ci] = lab; TO[0, ci] = float(r["t"])  # time of the whole snapshot run
                print(f"[{M}] {name} O {sc} {float(r['t']):.1f}s accs=" + " ".join(f"{int(e)}:{acc(y, l.astype(np.int64)):.3f}" for e, l in zip(r["epochs"], r["labs"])), flush=True)
                torch.cuda.empty_cache()
        except TimeoutError as e:
            with open(skipfile, "a") as f:
                f.write(f"{M}\t{name}\t{e} > {LIMIT:.0f}s\n")
            print("time-box skip", name, e, flush=True); continue
        except torch.cuda.OutOfMemoryError:
            with open(skipfile, "a") as f:
                f.write(f"{M}\t{name}\tCUDA OOM\n")
            print("OOM skip", name, flush=True); torch.cuda.empty_cache(); continue
        note = (f"{M} v2 (after calibration): official network/loss/training code; L = raw features (official loader "
                f"convention), argparse-default epochs; see baselines/py/deep_mvc.py and NEW_BASELINES.md")
        common.save_cache(M, name, LO, C, [O_SEED], TO, k=k, suffix="_O", default_config=C.index(dflt),
                          note="protocol O: seed 5489, grid = scaling {raw, minmax} x official per-dataset epoch values; "
                               "time = whole snapshot run (shared by the epochs of one scaling) | " + note)
        U = None if "U" not in resL[0] else np.stack([r["U"] for r in resL])[:, None]
        common.save_cache(M, name, np.stack([r["lab"] for r in resL])[:, None], [dflt], list(range(args.seeds)),
                          [[float(r["t"])] for r in resL], U=U, k=k, note=note)
        print(f"[{M}] saved {name}: O best={max(acc(y, l.astype(np.int64)) for l in LO[0]):.4f} "
              f"O default={acc(y, LO[0, C.index(dflt)].astype(np.int64)):.4f} L mean={np.mean([acc(y, r['lab'].astype(np.int64)) for r in resL]):.4f}", flush=True)
        del Xs; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
