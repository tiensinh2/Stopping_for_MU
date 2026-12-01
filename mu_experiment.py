"""Stopping-point unlearning experiment (simple version).

Rule under test: J(k) = L_R(k) + lam * |L_F(k) - L_F^pre|, stop at argmin_k J(k).
Pipeline: stage1 (theta_pre on R1) -> stage2 (theta0 on R2 u F) -> 3 oracles (R2 only)
-> premise check -> unlearning (ga/ft/salun/scrub) with snapshots every 10 steps
-> evaluation of stopping rules vs. oracle -> aggregate + criteria verdicts.

Usage:
  python mu_experiment.py --preset smoke --out runs/smoke
  python mu_experiment.py --preset full  --out runs/full
  python mu_experiment.py --preset full  --out runs/full --stage aggregate
"""
import argparse
import copy
import csv
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)

PRESETS = {
    "smoke": dict(n_D=3000, n_V=500, n_T=1000, n_F=60, n_Reval=500, e1=3, e2=2, width=16,
                  steps=100, lr_check_steps=20, bs=128, seeds=[0, 1], n_oracle=3,
                  fixed_K=[5, 15, 50]),
    "full": dict(n_D=45000, n_V=5000, n_T=10000, n_F=450, n_Reval=5000, e1=100, e2=20, width=64,
                 steps=2000, unlearn_epochs=300, lr_check_steps=200, bs=128, seeds=[0, 1, 2, 3, 4], n_oracle=3,
                 fixed_K=[100, 300, 1000]),
}
SNAP_EVERY = 10
LR_GRID = [0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001, 5e-4, 2e-4, 1e-4, 5e-5, 2e-5, 1e-5]
LAMBDAS = [0.3, 1.0, 3.0]


# ----------------------------------------------------------------------------- model
class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.sc = None
        if stride != 1 or cin != cout:
            self.sc = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        o = Fn.relu(self.b1(self.c1(x)))
        o = self.b2(self.c2(o))
        return Fn.relu(o + (x if self.sc is None else self.sc(x)))


class ResNet18(nn.Module):
    def __init__(self, width=64, num_classes=10):
        super().__init__()
        w = width
        self.stem = nn.Sequential(nn.Conv2d(3, w, 3, 1, 1, bias=False), nn.BatchNorm2d(w), nn.ReLU())
        cfg, layers, cin = [(w, 1), (2 * w, 2), (4 * w, 2), (8 * w, 2)], [], w
        for cout, stride in cfg:
            layers += [Block(cin, cout, stride), Block(cout, cout, 1)]
            cin = cout
        self.layers = nn.Sequential(*layers)
        self.fc = nn.Linear(cin, num_classes)

    def forward(self, x):
        x = self.layers(self.stem(x))
        return self.fc(Fn.adaptive_avg_pool2d(x, 1).flatten(1))


# ----------------------------------------------------------------------------- data
class Data:
    """All images kept on device as uint8; train+test concatenated, indices into this tensor."""

    def __init__(self, root, device, cfg, synthetic=False):
        if synthetic:  # pipeline test only: class-dependent noisy images
            r = np.random.RandomState(0)
            y = r.randint(0, 10, 60000)
            proto = r.randint(0, 255, (10, 32, 32, 3)).astype(np.float32)
            x = np.clip(0.5 * proto[y] + 0.5 * r.randint(0, 255, (60000, 32, 32, 3)), 0, 255).astype(np.uint8)
        else:
            import torchvision
            tr = torchvision.datasets.CIFAR10(root, train=True, download=True)
            te = torchvision.datasets.CIFAR10(root, train=False, download=True)
            x = np.concatenate([tr.data, te.data])
            y = np.concatenate([np.array(tr.targets), np.array(te.targets)])
        self.X = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().to(device)
        self.Y = torch.from_numpy(y).long().to(device)
        self.device = device
        rng = np.random.RandomState(1234)  # fixed D/V/T split shared by all seeds
        perm = rng.permutation(50000)
        self.D = perm[:50000 - 5000][:cfg["n_D"]]
        self.V = perm[45000:][:cfg["n_V"]]
        self.T = (50000 + rng.permutation(10000))[:cfg["n_T"]]
        self.mean, self.std = MEAN.to(device), STD.to(device)

    def batch(self, idx, aug=False):
        x = self.X[idx].float().div_(255)
        x = (x - self.mean) / self.std
        if aug:
            n = x.size(0)
            xp = Fn.pad(x, (4, 4, 4, 4))
            i = torch.randint(0, 9, (n,), device=x.device)
            j = torch.randint(0, 9, (n,), device=x.device)
            ar = torch.arange(32, device=x.device)
            rows = (i[:, None] + ar)[:, :, None]
            cols = (j[:, None] + ar)[:, None, :]
            x = xp[torch.arange(n, device=x.device)[:, None, None], :, rows, cols].permute(0, 3, 1, 2)
            flip = torch.rand(n, device=x.device) < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(3), x)
        return x.contiguous(), self.Y[idx]


def autocast(dev):
    return torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda")  # T4: fp16, no bf16


def make_scaler(dev):
    return torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")


@torch.no_grad()
def eval_logits(model, data, idx, bs=1000):
    model.eval()
    idx_t = torch.as_tensor(idx, device=data.device)
    out = []
    for s in range(0, len(idx_t), bs):
        x, _ = data.batch(idx_t[s:s + bs])
        with autocast(data.device):
            out.append(model(x).float())
    return torch.cat(out)


def split_for_seed(data, cfg, seed):
    rng = np.random.RandomState(seed)
    D = rng.permutation(data.D)
    n1 = int(0.7 * len(D))
    R1, P = D[:n1], D[n1:]
    P = rng.permutation(P)
    F, R2 = P[:cfg["n_F"]], P[cfg["n_F"]:]
    R = np.concatenate([R1, R2])
    Reval = rng.permutation(R)[:cfg["n_Reval"]]
    return dict(R1=R1, F=F, R2=R2, R=R, Reval=Reval)


def train(model, data, idx, epochs, lr, wd, bs, warmup, seed, log=None):
    dev = data.device
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.as_tensor(idx, device=dev)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=wd)
    scaler = make_scaler(dev)
    spe = math.ceil(len(idx) / bs)
    total, W, it = epochs * spe, warmup * spe, 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(idx), generator=g).to(dev)
        for s in range(0, len(idx), bs):
            b = idx[perm[s:s + bs]]
            if len(b) < 2:
                continue
            cur = lr * (it + 1) / W if it < W else 0.5 * lr * (1 + math.cos(math.pi * (it - W) / max(1, total - W)))
            for pg in opt.param_groups:
                pg["lr"] = cur
            x, y = data.batch(b, aug=True)
            with autocast(dev):
                loss = Fn.cross_entropy(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            it += 1
        if log and (ep % max(1, epochs // 5) == 0 or ep == epochs - 1):
            log(f"    ep {ep + 1}/{epochs} last-batch loss {loss.item():.4f}")
    return model


# ----------------------------------------------------------------------------- snapshots
def make_snapfn(data, sp, cfg):
    sets = dict(R=sp["Reval"], F=sp["F"], V=data.V, T=data.T)
    sizes = {k: len(v) for k, v in sets.items()}
    all_idx = np.concatenate([sets[k] for k in "RFVT"])
    offs = np.cumsum([0] + [sizes[k] for k in "RFVT"])
    ys = data.Y[torch.as_tensor(all_idx, device=data.device)]

    def snap(model):
        lg = eval_logits(model, data, all_idx)
        loss = Fn.cross_entropy(lg, ys, reduction="none")
        lp = Fn.log_softmax(lg, 1)
        ent = -(lp.exp() * lp).sum(1)
        correct = (lg.argmax(1) == ys).float()
        out = {}
        for n, k in enumerate("RFVT"):
            a, b = offs[n], offs[n + 1]
            out["L_" + k] = loss[a:b].mean().item()
            out["A_" + k] = 100 * correct[a:b].mean().item()
            if k == "F":
                out["ell"] = loss[a:b].cpu().numpy()
                out["probF"] = torch.softmax(lg[a:b], 1).cpu().numpy()
            if k in ("V", "T"):  # per-sample loss for RMIA / loss-MIA
                out["loss" + k] = loss[a:b].cpu().numpy()
            if k in ("R", "F", "T"):  # per-sample entropy for MIA-efficacy
                out["ent" + k] = ent[a:b].cpu().numpy()
        return out

    return snap


def stack(snaps):
    keys = snaps[0].keys()
    return {k: np.stack([np.asarray(s[k]) for s in snaps]) for k in keys}


# ----------------------------------------------------------------------------- unlearning
def saliency_mask(model, data, F_idx, bs=128):
    model.train()
    for p in model.parameters():
        p.grad = None
    F_t = torch.as_tensor(F_idx, device=data.device)
    for s in range(0, len(F_t), bs):
        x, y = data.batch(F_t[s:s + bs])
        with autocast(data.device):
            loss = Fn.cross_entropy(model(x).float(), y, reduction="sum") / len(F_t)
        (loss * 1024).backward()  # constant scale against fp16 underflow; only ranking matters
    grads = [p.grad.abs().flatten() for p in model.parameters()]
    flat = torch.cat(grads)
    thr = torch.kthvalue(flat.cpu(), flat.numel() // 2).values.item()
    mask = [(g >= thr).float().view_as(p) for g, p in zip(grads, model.parameters())]
    for p in model.parameters():
        p.grad = None
    return mask


def run_unlearn(method, model0, lr, steps, data, sp, snapfn, seed, bs=128, snap_every=SNAP_EVERY,
                final_only=False, early=None, stop_fn=None):
    """steps = max steps. early = dict(LF_pre, lam, q): stop for real when J-online fires
    (J has dropped below J(0) and did not improve for q consecutive snapshots).
    stop_fn(snapshot) -> bool: generic stop test called after every snapshot (used by stage toretrain)."""
    dev = data.device
    g = torch.Generator(device="cpu").manual_seed(seed)
    model = copy.deepcopy(model0)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    scaler = make_scaler(dev)
    R_t, F_t = torch.as_tensor(sp["R"], device=dev), torch.as_tensor(sp["F"], device=dev)
    teacher = copy.deepcopy(model0).eval() if method == "scrub" else None
    mask = saliency_mask(copy.deepcopy(model0), data, sp["F"]) if method == "salun" else None
    snaps = [] if final_only else [snapfn(model)]
    diverged = False
    stopped = None
    if early is not None:
        Jf = lambda s: s["L_R"] + early["lam"] * abs(s["L_F"] - early["LF_pre"])
        J0 = Jf(snaps[0])
        best_J, since, below = J0, 0, False

    def sample(pool):
        return pool[torch.randint(0, len(pool), (bs,), generator=g).to(dev)]

    for step in range(1, steps + 1):
        model.train()
        rx, ry = data.batch(sample(R_t), aug=True)
        fx, fy = data.batch(sample(F_t), aug=True)
        with autocast(dev):
            if method == "ft":
                loss = Fn.cross_entropy(model(rx).float(), ry)
            elif method == "ga":
                loss = -Fn.cross_entropy(model(fx).float(), fy)
            elif method == "salun":
                rl = torch.randint(0, 10, fy.shape, generator=g).to(dev)
                rl = torch.where(rl == fy, (rl + 1) % 10, rl)
                loss = Fn.cross_entropy(model(fx).float(), rl) + Fn.cross_entropy(model(rx).float(), ry)
            elif method == "scrub":
                if step % 2 == 1:  # max step on forget set
                    with torch.no_grad():
                        pt = torch.softmax(teacher(fx).float(), 1)
                    loss = -Fn.kl_div(Fn.log_softmax(model(fx).float(), 1), pt, reduction="batchmean")
                else:  # min step on retain set
                    with torch.no_grad():
                        pt = torch.softmax(teacher(rx).float(), 1)
                    so = model(rx).float()
                    loss = Fn.kl_div(Fn.log_softmax(so, 1), pt, reduction="batchmean") + Fn.cross_entropy(so, ry)
            else:
                raise ValueError(method)
        if not torch.isfinite(loss):
            diverged = True
            break
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if mask is not None:
            for p, m in zip(model.parameters(), mask):
                p.grad.mul_(m)
        scaler.step(opt)
        scaler.update()
        if not final_only and step % snap_every == 0:
            snaps.append(snapfn(model))
            if stop_fn is not None and stop_fn(snaps[-1]):
                stopped = step
                break
            if early is not None:
                Jk = Jf(snaps[-1])
                below = below or Jk < J0
                if Jk < best_J:
                    best_J, since = Jk, 0
                elif below:
                    since += 1
                if below and since >= early["q"]:
                    stopped = step
                    break
    if final_only:
        return None if diverged else snapfn(model)
    if diverged:
        while len(snaps) < steps // snap_every + 1:
            snaps.append(snaps[-1])
    return stack(snaps), diverged, stopped


def pick_lr(method, model0, data, sp, snapfn, cfg, seed, log, n_trials=0):
    """Rule: largest lr such that L_V after lr_check_steps steps <= 1.2 * L_V(0).
    n_trials=0 -> descending grid. n_trials>0 -> Optuna (TPE) search over log-uniform lr in
    [1e-5, 0.1], maximising log10(lr) subject to the same constraint (no oracle / J used)."""
    LV0 = snapfn(model0)["L_V"]
    limit = 1.2 * LV0

    def probe(lr):
        s = run_unlearn(method, model0, lr, cfg["lr_check_steps"], data, sp, snapfn, seed, final_only=True)
        lv = float("inf") if s is None or not np.isfinite(s["L_V"]) else float(s["L_V"])
        log(f"    lr {lr:.3g}: L_V {'div' if lv == float('inf') else '%.4f' % lv} (limit {limit:.4f}) -> "
            f"{'OK' if lv <= limit else 'no'}")
        return lv

    if n_trials <= 0:
        for lr in LR_GRID:
            if probe(lr) <= limit:
                return lr
        return LR_GRID[-1]

    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        lr = trial.suggest_float("lr", 1e-5, 0.1, log=True)
        lv = probe(lr)
        if lv <= limit:
            return math.log10(lr)  # feasible: bigger lr is better
        # infeasible: always worse than any feasible lr (log10 <= -1); less violation is better
        return -1.0 - 10.0 - min(math.log10(max(lv / limit, 1.0)) + 1e-9, 20.0)

    # few random startup trials so TPE actually guides most of the search (default 10 > our whole budget)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=5))
    study.enqueue_trial({"lr": 1e-3})
    study.optimize(objective, n_trials=n_trials)
    feas = [t for t in study.trials if t.value is not None and t.value > -10.0]  # feasible: [-5,-1]; infeasible <= -11
    if not feas:
        log("    optuna: no feasible lr found, using 1e-5")
        return 1e-5
    best = max(feas, key=lambda t: t.value).params["lr"]
    log(f"    optuna best feasible lr = {best:.4g} ({len(feas)}/{n_trials} trials feasible)")
    return best


# ----------------------------------------------------------------------------- analysis
def smooth3(v):
    p = np.pad(v, 1, mode="edge")
    return (p[:-2] + p[1:-1] + p[2:]) / 3


def J_curve(traj, lam, LF_pre):
    return traj["L_R"] + lam * np.abs(traj["L_F"] - LF_pre)


def j_online(J, q=10):
    best_k, best_J, since, below = 0, J[0], 0, False
    for k in range(len(J)):
        if J[k] < J[0]:
            below = True
        if J[k] < best_J:
            best_k, best_J, since = k, J[k], 0
        elif below:
            since += 1
        if below and since >= q:
            return best_k
    return best_k


# ---- MU metrics: membership inference of F vs. held-out T, with retrain (oracle) models as reference.
# Forgetting works if F looks like non-member data: AUC ~ 0.5, TPR@1%FPR ~ 1%; compare to the retrain value.
RMIA_A, RMIA_GAMMA = 0.3, 2.0


def _auc(pos, neg):
    from sklearn.metrics import roc_auc_score
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    return float(roc_auc_score(y, np.r_[pos, neg]))


def _tpr_at_fpr(pos, neg, fpr=0.01):
    return float((np.asarray(pos) > np.quantile(neg, 1 - fpr)).mean())


def _rmia_ratio(loss, ref_losses):
    """Offline RMIA: Pr(x|theta) / Pr(x), Pr(x) ~ 0.5*((1+a)*mean_ref Pr(x|ref) + (1-a)) (refs = retrain models)."""
    p = np.exp(-np.asarray(loss, np.float64))
    pref = np.mean([np.exp(-np.asarray(r, np.float64)) for r in ref_losses], 0)
    return p / (0.5 * ((1 + RMIA_A) * pref + (1 - RMIA_A)))


def _rmia_score(x_ratio, z_ratio):
    """Fraction of population samples z with ratio_x / ratio_z >= gamma."""
    zs = np.sort(RMIA_GAMMA * z_ratio)
    return np.searchsorted(zs, x_ratio, side="right") / len(zs)


def _mia_eff(entR, entT, entF, seed=0):
    """SalUn MIA-efficacy: logistic regression on entropy (retain=member vs test=non-member),
    returns the fraction of F predicted as NON-member (higher = more forgotten)."""
    from sklearn.linear_model import LogisticRegression
    rng = np.random.RandomState(seed)
    n = min(len(entR), len(entT))
    f = lambda e: np.log(np.asarray(e, np.float64) + 1e-8).reshape(-1, 1)
    X = np.r_[f(entR[rng.choice(len(entR), n, replace=False)]), f(entT[rng.choice(len(entT), n, replace=False)])]
    mu, sd = X.mean(), X.std() + 1e-8
    clf = LogisticRegression(class_weight="balanced").fit((X - mu) / sd, np.r_[np.ones(n), np.zeros(n)])
    return float((clf.predict((f(entF) - mu) / sd) == 0).mean())


def _js(p, q):
    kl = lambda a, b: np.sum(a * (np.log(np.clip(a, 1e-8, 1)) - np.log(np.clip(b, 1e-8, 1))), 1)
    m = 0.5 * (p + q)
    return float(np.mean(0.5 * kl(p, m) + 0.5 * kl(q, m)))


def mu_metrics(ell, lossT, lossV, entR, entF, entT, ref):
    """ref: dict F/T/V -> list of per-sample loss arrays of the retrain (oracle) reference models."""
    zr = _rmia_ratio(lossV, ref["V"])  # population for RMIA
    sF = _rmia_score(_rmia_ratio(ell, ref["F"]), zr)
    sT = _rmia_score(_rmia_ratio(lossT, ref["T"]), zr)
    return dict(mia_eff=_mia_eff(entR, entT, entF), loss_auc=_auc(-np.asarray(ell), -np.asarray(lossT)),
                rmia_auc=_auc(sF, sT), rmia_tpr=_tpr_at_fpr(sF, sT))


def oracle_stats(oracle_snaps):
    ells = np.stack([o["ell"] for o in oracle_snaps])  # (m, nF)
    mu = ells.mean(0)
    m = len(ells)
    nu = np.mean([np.abs(ells[i] - np.delete(ells, i, 0).mean(0)).mean() for i in range(m)])
    mean = {k: float(np.mean([o[k] for o in oracle_snaps]))
            for k in ["L_R", "L_F", "L_V", "L_T", "A_F", "A_R", "A_V", "A_T"]}
    probs = np.mean([o["probF"] for o in oracle_snaps], 0)
    refs = {k: [o[key] for o in oracle_snaps] for k, key in (("F", "ell"), ("T", "lossT"), ("V", "lossV"))}
    loo = []  # each oracle is scored with the OTHER oracles as references (leave-one-out)
    for i, o in enumerate(oracle_snaps):
        r_i = {k: [v for jx, v in enumerate(vs) if jx != i] for k, vs in refs.items()}
        loo.append(mu_metrics(o["ell"], o["lossT"], o["lossV"], o["entR"], o["entF"], o["entT"], r_i))
    mia = {k: float(np.mean([l[k] for l in loo])) for k in loo[0]}
    return dict(mu=mu, nu=float(nu), mean=mean, probs=probs, refs=refs, mia=mia)


def metrics_at(snap, j, orc, dFs, regret_ref, extra_auc=None):
    """snap: stacked arrays; j: index; returns metric dict for the chosen snapshot."""
    ell = snap["ell"][j]
    dF = float(np.abs(ell - orc["mu"]).mean())
    nu = orc["nu"]
    pO, p = orc["probs"], np.clip(snap["probF"][j], 1e-8, 1)
    gkl = float(np.mean(np.sum(pO * (np.log(np.clip(pO, 1e-8, 1)) - np.log(p)), 1)))
    gaps = {k: abs(float(snap[k][j]) - orc["mean"][k]) for k in orc["mean"]}
    dFs_j = dFs[j] if dFs is not None else dF
    mm = mu_metrics(ell, snap["lossT"][j], snap["lossV"][j], snap["entR"][j], snap["entF"][j], snap["entT"][j],
                    orc["refs"])
    mia = dict(mm, js_F=_js(snap["probF"][j], pO))
    mia_gap = {k: abs(mm[k] - orc["mia"][k]) for k in mm}
    return dict(dF_nu=dF / nu, regret=(dFs_j - regret_ref) / nu, dAT=gaps["A_T"],
                gapavg=float(np.mean([gaps[k] for k in ["A_F", "A_R", "A_V", "A_T"]])),
                G_KL=gkl, auc_gap=extra_auc, gaps=gaps, mia=mia, mia_gap=mia_gap)


def evaluate_rules(traj, pre, orc, LF_pre, cfg):
    n = len(traj["L_F"])
    dF_raw = np.abs(traj["ell"] - orc["mu"]).mean(1)
    dFs = smooth3(dF_raw)
    ref = float(dFs.min())
    held = np.where(traj["L_F"] >= traj["L_V"])[0]
    sel = {"none": 0, **{f"K{K}": min(K // SNAP_EVERY, n - 1) for K in cfg["fixed_K"]},
           "heldout": int(held[0]) if len(held) else n - 1}
    for lam in LAMBDAS:
        J = J_curve(traj, lam, LF_pre)
        sel[f"J_l{lam:g}"] = int(np.argmin(J))
    sel["Jonline"] = j_online(J_curve(traj, 1.0, LF_pre))
    sel["oracle_best"] = int(np.argmin(dFs))
    res = {}
    for name, j in sel.items():
        auc = float(dF_raw[:j + 1].mean() / orc["nu"])
        r = metrics_at(traj, j, orc, dFs, ref, auc)
        r["k"] = j * SNAP_EVERY
        res[name] = r
    r = metrics_at(pre, 0, orc, None, ref, float(np.abs(pre["ell"][0] - orc["mu"]).mean() / orc["nu"]))
    r["regret"] = (float(np.abs(pre["ell"][0] - orc["mu"]).mean()) - ref) / orc["nu"]
    r["k"] = -1
    res["rollback"] = r
    return res


# ----------------------------------------------------------------------------- pipeline
def get_model(width, dev):
    return ResNet18(width).to(dev).to(memory_format=torch.channels_last)


def run_seed(seed, cfg, data, args, log):
    dev = data.device
    sd = os.path.join(args.out, f"seed{seed}")
    os.makedirs(sd, exist_ok=True)
    sp = split_for_seed(data, cfg, seed)
    snapfn = make_snapfn(data, sp, cfg)
    path = lambda n: os.path.join(sd, n)

    def load_or_train(name, fn):
        if os.path.exists(path(name)):
            m = get_model(cfg["width"], dev)
            m.load_state_dict(torch.load(path(name), map_location=dev))
            return m
        m = fn()
        torch.save(m.state_dict(), path(name))
        return m

    # Stage 1
    def stage1():
        log(f"[seed {seed}] stage 1 on R1 ({len(sp['R1'])} imgs, {cfg['e1']} epochs)")
        torch.manual_seed(seed)
        return train(get_model(cfg["width"], dev), data, sp["R1"], cfg["e1"], 0.1, 5e-4, cfg["bs"],
                     min(5, max(1, cfg["e1"] // 20)), seed, log)

    theta_pre = load_or_train("theta_pre.pt", stage1)
    pre = stack([snapfn(theta_pre)])  # eval pass (eval mode, no aug) BEFORE learning F
    LF_pre = float(pre["L_F"][0])
    log(f"[seed {seed}] theta_pre: A_T {pre['A_T'][0]:.2f}  L_F^pre {LF_pre:.4f}")

    # Stage 2 (repeat F x1, x5, x10 until F is learned)
    def finetune(base, R2_idx, F_idx, tag, s):
        for rep in [1, 5, 10] if F_idx is not None else [1]:
            idx = R2_idx if F_idx is None else np.concatenate([R2_idx, np.tile(F_idx, rep)])
            m = copy.deepcopy(base)
            torch.manual_seed(s)
            train(m, data, idx, cfg["e2"], 0.01, 5e-4, cfg["bs"], 0, s, log)
            if F_idx is None:
                return m, rep
            LF = snapfn(m)["L_F"]
            log(f"  {tag}: F repeated x{rep}: L_F {LF:.4f} (need < {0.2 * LF_pre:.4f})")
            if LF < 0.2 * LF_pre:
                return m, rep
        return m, rep

    def stage2():
        log(f"[seed {seed}] stage 2 -> theta0 on R2 u F")
        m, rep = finetune(theta_pre, sp["R2"], sp["F"], "theta0", seed + 100)
        json.dump(dict(rep=rep), open(path("rep.json"), "w"))
        return m

    theta0 = load_or_train("theta0.pt", stage2)
    s0 = snapfn(theta0)
    f_learned = s0["L_F"] < 0.2 * LF_pre
    log(f"[seed {seed}] theta0: L_F {s0['L_F']:.4f} A_F {s0['A_F']:.1f} A_T {s0['A_T']:.2f} F learned: {f_learned}")

    # Oracles
    oracles = []
    for m_i in range(cfg["n_oracle"]):
        om = load_or_train(f"oracle{m_i}.pt",
                           lambda m_i=m_i: (log(f"[seed {seed}] oracle {m_i}"),
                                            finetune(theta_pre, sp["R2"], None, "oracle", seed * 10 + 200 + m_i)[0])[1])
        oracles.append(snapfn(om))
    orc = oracle_stats(oracles)

    # Premise check (5.1)
    d_pre = float(np.abs(pre["ell"][0] - orc["mu"]).mean())
    premise = dict(d_pre=d_pre, nu=orc["nu"], d_pre_nu=d_pre / orc["nu"],
                   dLF_pre_nu=abs(LF_pre - orc["mean"]["L_F"]) / orc["nu"],
                   LF_pre=LF_pre, LF_oracle=orc["mean"]["L_F"], A_T_pre=float(pre["A_T"][0]),
                   A_T_oracle=orc["mean"]["A_T"], F_learned=bool(f_learned),
                   LF_theta0=s0["L_F"], A_T_theta0=s0["A_T"], oracle_mia=orc["mia"], oracle_mean=orc["mean"])
    np.save(path("oracle_mu.npy"), orc["mu"])  # per-sample retrain loss on F, for gap-vs-step plots
    # per-sample retrain losses on F/T/V: RMIA references, so that tune / toretrain_report can score MIA offline
    np.savez_compressed(path("oracle_refs.npz"), **{k: np.stack(v) for k, v in orc["refs"].items()})
    json.dump(premise, open(path("premise.json"), "w"), indent=1)
    log(f"[seed {seed}] PREMISE d_pre/nu = {premise['d_pre_nu']:.2f} (<=5 ok, >10 reject); "
        f"|L_F^pre - L_F oracle|/nu = {premise['dLF_pre_nu']:.2f}")
    if premise["d_pre_nu"] > 10 and not args.force:
        log(f"[seed {seed}] premise rejected (d_pre/nu>10): skipping unlearning (use --force to continue)")
        return
    if args.stage == "train":
        return

    if args.stage == "toretrain":
        # Keep unlearning (no 300-epoch cap) until the model is as close to RETRAIN as it gets: stop when neither the
        # smoothed d_F/nu nor the mean accuracy gap (A_F, A_R, A_V; the test set is NOT used) set a new best for
        # `patience` snapshots, or at --toretrain_max_epochs. Uses retrain -> an oracle diagnostic, not a usable rule.
        spe = math.ceil(len(sp["F"]) / cfg["bs"])
        steps = args.toretrain_max_epochs * spe
        mu, nu, om = orc["mu"], orc["nu"], orc["mean"]
        for method in args.methods:
            rp = path(f"results_{method}.json")
            if not os.path.exists(rp):
                log(f"[seed {seed}] toretrain {method}: no results_{method}.json (run stage unlearn first), skipped")
                continue
            base = json.load(open(rp))["lr"]
            for mult in args.lr_mults:
                tag = "" if mult == 1.0 else f"_x{mult:g}"
                if os.path.exists(path(f"traj_{method}_toretrain{tag}.npz")):
                    continue
                st = dict(d=[], bd=float("inf"), bg=float("inf"), since=0)

                def stop_fn(s, st=st):
                    st["d"].append(float(np.abs(s["ell"] - mu).mean() / nu))
                    d = float(np.mean(st["d"][-3:]))  # causal 3-point smoothing
                    g = float(np.mean([abs(float(s[k]) - om[k]) for k in ("A_F", "A_R", "A_V")]))
                    imp = False
                    if d < st["bd"] - 1e-9:
                        st["bd"], imp = d, True
                    if g < st["bg"] - 1e-9:
                        st["bg"], imp = g, True
                    st["since"] = 0 if imp else st["since"] + 1
                    return st["since"] >= args.patience

                t = time.time()
                lr = base * mult
                traj, div, stopped = run_unlearn(method, theta0, lr, steps, data, sp, snapfn, seed, stop_fn=stop_fn)
                reason = "diverged" if div else "patience" if stopped else "max_epochs"
                np.savez_compressed(path(f"traj_{method}_toretrain{tag}.npz"),
                                    **{k: v for k, v in traj.items() if k != "probF"})
                json.dump(dict(lr=lr, mult=mult, base_lr=base, diverged=bool(div), stopped_step=stopped, reason=reason,
                               max_epochs=args.toretrain_max_epochs, patience=args.patience, spe=spe),
                          open(path(f"toretrain_{method}{tag}.json"), "w"))
                log(f"[seed {seed}] toretrain {method} lr={lr:g} (x{mult:g}) ran {(len(traj['L_F']) - 1) * SNAP_EVERY / spe:g} "
                    f"epochs ({reason}) in {time.time() - t:.0f}s")
        return

    # Unlearning
    for method in args.methods:
        rp = path(f"results_{method}.json")
        if os.path.exists(rp) and not args.redo:
            continue
        t = time.time()
        if args.redo and os.path.exists(rp) and not args.redo_lr:  # recompute trajectory/metrics, keep the lr found before
            lr = json.load(open(rp))["lr"]
            log(f"[seed {seed}] redo {method} with previous lr={lr:g}")
        else:
            log(f"[seed {seed}] unlearn {method}: lr selection")
            lr = pick_lr(method, theta0, data, sp, snapfn, cfg, seed, log, args.optuna_trials)
        steps = cfg["steps"]
        if cfg.get("unlearn_epochs"):  # 1 epoch = 1 pass over F
            steps = cfg["unlearn_epochs"] * math.ceil(len(sp["F"]) / cfg["bs"])
        early = None if args.no_early_stop else dict(LF_pre=LF_pre, lam=1.0, q=10)
        log(f"[seed {seed}] {method}: max {steps} steps, snapshot every {SNAP_EVERY}, "
            f"early stop (J-online, lam=1, q=10): {early is not None}")
        traj, div, stopped = run_unlearn(method, theta0, lr, steps, data, sp, snapfn, seed, early=early)
        log(f"[seed {seed}] {method}: " + (f"stopped early at step {stopped}" if stopped else f"ran to max {steps} steps"))
        np.savez_compressed(path(f"traj_{method}.npz"), **{k: v for k, v in traj.items() if k != "probF"})
        res = evaluate_rules(traj, pre, orc, LF_pre, cfg)
        txt = json.dumps(dict(lr=lr, diverged=bool(div), stopped_step=stopped, max_steps=steps, rules=res), indent=1,
                         default=lambda o: o.item() if hasattr(o, "item") else str(o))
        open(rp, "w").write(txt)
        log(f"[seed {seed}] {method} lr={lr:g} done in {time.time() - t:.0f}s | "
            + " ".join(f"{r}: k={v['k']} dF/nu={v['dF_nu']:.2f}" for r, v in res.items()
                       if r in ("none", "J_l1", "oracle_best", "rollback")))


# ----------------------------------------------------------------------------- aggregate
def med_iqr(v):
    v = np.asarray(v, float)
    return f"{np.median(v):.2f} [{np.percentile(v, 25):.2f},{np.percentile(v, 75):.2f}]"


def aggregate(args, cfg):
    seeds = [s for s in cfg["seeds"] if os.path.isdir(os.path.join(args.out, f"seed{s}"))]
    prem = {s: json.load(open(os.path.join(args.out, f"seed{s}", "premise.json")))
            for s in seeds if os.path.exists(os.path.join(args.out, f"seed{s}", "premise.json"))}
    lines = ["# Results", "", "## Premise check (5.1)", "",
             "| seed | A_T(theta_pre) | L_F^pre | L_F oracle | nu | d_pre/nu | abs(dL_F)/nu | F learned |",
             "|---|---|---|---|---|---|---|---|"]
    for s, p in prem.items():
        lines.append(f"| {s} | {p['A_T_pre']:.2f} | {p['LF_pre']:.4f} | {p['LF_oracle']:.4f} | {p['nu']:.4f} | "
                     f"{p['d_pre_nu']:.2f} | {p['dLF_pre_nu']:.2f} | {p['F_learned']} |")
    dpn = [p["d_pre_nu"] for p in prem.values()]
    cond1 = np.median(dpn) <= 5 if dpn else False
    premise_rejected = bool(dpn) and np.median(dpn) > 10
    lines += ["", f"Median d_pre/nu = {np.median(dpn):.2f} -> " +
              ("OK (<=5)" if cond1 else "REJECTED (>10)" if premise_rejected else "between 5 and 10"), ""]
    rules_order = ["none"] + [f"K{K}" for K in cfg["fixed_K"]] + ["heldout", "rollback", "J_l1", "Jonline",
                                                                  "oracle_best"]
    verdict = {}
    csv_rows = []
    for method in args.methods:
        R = {}
        for s in prem:
            rp = os.path.join(args.out, f"seed{s}", f"results_{method}.json")
            if os.path.exists(rp):
                R[s] = json.load(open(rp))
        if not R:
            continue
        for s in R:  # long-format table with every metric per (method, seed, rule) -> results_all.csv
            for rule in rules_order + [f"J_l{lam:g}" for lam in LAMBDAS if f"J_l{lam:g}" not in rules_order]:
                r = R[s]["rules"][rule]
                row = dict(method=method, seed=s, rule=rule, lr=R[s]["lr"], stopped_step=R[s].get("stopped_step"),
                           k=r["k"], dF_nu=r["dF_nu"], regret=r["regret"], dAT=r["dAT"], gapavg=r["gapavg"],
                           G_KL=r["G_KL"], auc_gap=r["auc_gap"])
                row.update({"gap_" + k: v for k, v in r["gaps"].items()})
                row.update(r.get("mia", {}))
                row.update({"mia_gap_" + k: v for k, v in r.get("mia_gap", {}).items()})
                csv_rows.append(row)
        lines += [f"## Method: {method} (seeds: {list(R)}; lr per seed: {[R[s]['lr'] for s in R]})", "",
                  "median [q25,q75] over seeds", "",
                  "| rule | k_hat | d_F/nu | regret | abs(dA_T) | gapavg | G_KL | auc_gap |",
                  "|---|---|---|---|---|---|---|---|"]
        for rule in rules_order:
            rows = [R[s]["rules"][rule] for s in R]
            lines.append(f"| {rule} | " + " | ".join(
                med_iqr([r[m] for r in rows]) for m in ["k", "dF_nu", "regret", "dAT", "gapavg", "G_KL", "auc_gap"]) + " |")
        if all("mia" in R[s]["rules"]["none"] for s in R):
            cols = [("mia_eff", "MIA-eff (SalUn)"), ("loss_auc", "loss-MIA AUC"), ("rmia_auc", "RMIA AUC"),
                    ("rmia_tpr", "RMIA TPR@1%FPR")]
            lines += ["", f"MU metrics vs retrain, method {method} (cell = value / abs gap to retrain; "
                      "AUC ~0.5 and low TPR = forgotten; MIA-eff higher = forgotten; JS_F lower = closer to retrain)", "",
                      "| rule | " + " | ".join(c[1] for c in cols) + " | JS_F |", "|---" * (len(cols) + 2) + "|"]
            if all("oracle_mia" in prem[s] for s in R):
                lines.append("| retrain (oracle, leave-one-out refs) | " + " | ".join(
                    f"{np.median([prem[s]['oracle_mia'][k] for s in R]):.3f} / 0" for k, _ in cols) + " | 0 |")
            for rule in rules_order:
                rows = [R[s]["rules"][rule] for s in R]
                cells = [f"{np.median([r['mia'][k] for r in rows]):.3f} / {np.median([r['mia_gap'][k] for r in rows]):.3f}"
                         for k, _ in cols]
                lines.append(f"| {rule} | " + " | ".join(cells) + f" | {np.median([r['mia']['js_F'] for r in rows]):.3f} |")
        gkeys = ["L_R", "L_F", "L_V", "L_T", "A_R", "A_F", "A_V", "A_T"]
        lines += ["", f"Gap to RETRAIN (oracle = mean of {cfg['n_oracle']} models fine-tuned from theta_pre on R2 only), "
                  f"method {method}: median abs gap over seeds; loss in nats, A_* in accuracy points", "",
                  "| rule | " + " | ".join(gkeys) + " |", "|---" * (len(gkeys) + 1) + "|"]
        if all("oracle_mean" in prem[s] for s in R):
            lines.append("| **retrain (absolute value)** | " + " | ".join(
                f"{np.median([prem[s]['oracle_mean'][k] for s in R]):.3f}" if k[0] == "L" else
                f"{np.median([prem[s]['oracle_mean'][k] for s in R]):.2f}" for k in gkeys) + " |")
        for rule in rules_order:
            rows = [R[s]["rules"][rule] for s in R]
            lines.append(f"| {rule} | " + " | ".join(
                f"{np.median([r['gaps'][k] for r in rows]):.3f}" if k[0] == "L" else
                f"{np.median([r['gaps'][k] for r in rows]):.2f}" for k in gkeys) + " |")
        lines += ["", f"Sensitivity to lambda (J-argmin), method {method}:", "",
                  "| lambda | k_hat | d_F/nu | regret | abs(dA_T) |", "|---|---|---|---|---|"]
        for lam in LAMBDAS:
            rows = [R[s]["rules"][f"J_l{lam:g}"] for s in R]
            lines.append(f"| {lam:g} | " + " | ".join(med_iqr([r[m] for r in rows])
                                                      for m in ["k", "dF_nu", "regret", "dAT"]) + " |")
        lines.append("")
        med = lambda rule, m: float(np.median([R[s]["rules"][rule][m] for s in R]))
        fixed = ["none"] + [f"K{K}" for K in cfg["fixed_K"]] + ["heldout"]
        c2 = med("J_l1", "regret") <= 2 and all(med("J_l1", "regret") < med(r, "regret") for r in fixed)
        c3 = med("J_l1", "dAT") <= 1
        c4 = (med("rollback", "dAT") - med("J_l1", "dAT") >= 1) and (med("J_l1", "dF_nu") <= med("rollback", "dF_nu") + 2)
        k0_frac = np.mean([R[s]["rules"]["J_l1"]["k"] == 0 for s in R])
        verdict[method] = dict(
            c2=bool(c2), c3=bool(c3), c4=bool(c4),
            rej_k0=bool(k0_frac >= 0.5), rej_noimprove=bool(med("J_l1", "regret") >= med("none", "regret")),
            rej_fixed_beats=bool(any(med(r, "regret") < med("J_l1", "regret") for r in fixed[1:-1])))
    lines += ["## Criteria (section 7), per method", "",
              "| method | 1 premise<=5 | 2 regret | 3 abs(dA_T)<=1 | 4 vs rollback | SUCCESS | reject: k=0 in >=half | reject: not better than no-unlearn |",
              "|---|---|---|---|---|---|---|---|"]
    for m, v in verdict.items():
        ok = cond1 and v["c2"] and v["c3"] and v["c4"]
        lines.append(f"| {m} | {cond1} | {v['c2']} | {v['c3']} | {v['c4']} | **{ok}** | {v['rej_k0']} | {v['rej_noimprove']} |")
    lines += ["", "Reject also if a fixed-K beats J-argmin for every method, or premise d_pre/nu>10: "
              f"premise rejected = {premise_rejected}.", ""]
    txt = "\n".join(lines)
    open(os.path.join(args.out, "results.md"), "w", encoding="utf-8").write(txt)
    if csv_rows:
        fields = list(dict.fromkeys(k for row in csv_rows for k in row))
        with open(os.path.join(args.out, "results_all.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, restval="")
            w.writeheader()
            w.writerows(csv_rows)
    print(txt)


# ----------------------------------------------------------------------------- toretrain: best epoch vs retrain
# Stage `toretrain` (GPU) keeps unlearning past the 300-epoch cap until the model is as close to RETRAIN as it gets
# (patience on d_F/nu and the A_F/A_R/A_V gap), and `toretrain_report` (CPU) reads off the epoch of the minimum gap for
# several targets and compares it with the epoch chosen by J. Retrain is used => oracle diagnostic, not a stopping rule.
# Epoch = step / ceil(|F| / batch size); snapshots are every SNAP_EVERY steps.
def _best_epochs(p, spe, lam=1.0, q=10):
    names = TUNE_KEYS + ["dF_nu"]
    out = {}
    for i, n in enumerate(names):
        k = int(np.argmin(smooth3(p["G"][:, i])))
        out[n] = (k * SNAP_EVERY / spe, float(p["G"][k, i]), k)
    k = int(np.argmin(smooth3(p["score"])))
    out["score5"] = (k * SNAP_EVERY / spe, float(p["score"][k]), k)
    if p["M"] is not None:  # forget group only: mean percentile rank of the gaps of A_F, mia_eff, loss_auc, rmia_auc, rmia_tpr
        from scipy.stats import rankdata
        F = np.column_stack([p["G"][:, TUNE_KEYS.index("A_F")], p["M"]])
        sf = ((rankdata(F, axis=0) - 1) / max(len(F) - 1, 1)).mean(1)
        k = int(np.argmin(smooth3(sf)))
        out["forget5"] = (k * SNAP_EVERY / spe, float(sf[k]), k)
    J = p["LR"] + lam * np.abs(p["LF"] - p["LFpre"])
    for name, k in (("J_argmin", int(np.argmin(J))), ("J_online", j_online(J, q))):
        out[name] = (k * SNAP_EVERY / spe, float(p["score"][k]), k)
    out["epoch0_dF_nu"] = (0.0, float(p["G"][0, -1]), 0)
    return out


def _metric_table(pl, spe, lam, label):
    """Per-metric view (no d_F/nu): gap to retrain at epoch 0 (before unlearning), at the epoch where that metric is
    closest to retrain, and at the J-argmin epoch. pl: list of trajectories (one per seed)."""
    names = TUNE_KEYS + (MIA_KEYS if all(p["M"] is not None for p in pl) else [])
    rows = []
    for i, n in enumerate(names):
        e0, eb, gb, ej, gj, dj = [], [], [], [], [], []
        for p in pl:
            A = p["G"][:, i] if i < len(TUNE_KEYS) else p["M"][:, i - len(TUNE_KEYS)]
            kb = int(np.argmin(smooth3(A)))
            kj = int(np.argmin(p["LR"] + lam * np.abs(p["LF"] - p["LFpre"])))
            e0.append(A[0]); eb.append(kb * SNAP_EVERY / spe); gb.append(A[kb])
            ej.append(kj * SNAP_EVERY / spe); gj.append(A[kj]); dj.append((kj - kb) * SNAP_EVERY / spe)
        m = lambda v, f="{:.3f}": f.format(np.median(v))
        rows.append(f"| {n}{' (held-out, not used to stop)' if n in TUNE_HELDOUT else ''} | {m(e0)} | {m(eb, '{:.1f}')} | "
                    f"{m(gb)} | {m(ej, '{:.1f}')} | {m(gj)} | {m(dj, '{:+.1f}')} |")
    return ([f"Per-metric view, {label} (J lambda = {lam:g}); median over seeds, gaps are |value - retrain|, "
             "loss in nats, A_* in accuracy points, MIA metrics in their own units. 'gap at epoch 0' = BEFORE unlearning "
             "(theta0, F still learned); 'best epoch' = argmin of the 3-point smoothed gap of that single metric.", "",
             "| metric | gap at epoch 0 (before) | best epoch | gap at best | J-argmin epoch | gap at J-argmin | "
             "J-argmin minus best (epochs) |", "|---" * 7 + "|"] + rows + [""])


def toretrain_report(args, cfg):
    seeds = [s for s in cfg["seeds"] if os.path.isdir(os.path.join(args.out, f"seed{s}"))]
    spe = math.ceil(cfg["n_F"] / cfg["bs"])
    rng_ = lambda v: f"{np.median(v):.1f} [{np.min(v):.1f},{np.max(v):.1f}]"
    rows, lines = [], ["# Epoch at which the model is closest to RETRAIN (unlearning continued until no more improvement)", "",
                       f"1 epoch = {spe} steps (one pass over F); snapshot every {SNAP_EVERY / spe:g} epochs. The run continues "
                       f"until neither the smoothed d_F/nu nor the mean |A_F, A_R, A_V gap| improves for {args.patience} "
                       f"snapshots, or until {args.toretrain_max_epochs} epochs. Best epoch = argmin over the trajectory of "
                       "the 3-point smoothed gap to retrain. This uses retrain: it is a diagnostic / upper bound, not a "
                       "stopping rule. The test set (A_T, L_T) is not used to stop the run. "
                       "`score5` = mean percentile rank over the gaps of L_R, L_F, A_R, A_F and d_F/nu. "
                       "`forget5` = mean percentile rank over the gaps of A_F, mia_eff, loss_auc, rmia_auc and rmia_tpr "
                       "(forget group only: one epoch for the whole group). "
                       "'at end' = number of seeds whose best epoch is in the last 2 snapshots of the run "
                       "(the minimum was not reached, so the true best epoch is >= the value shown). Cells are "
                       "median [min,max] over seeds.", ""]
    for method in args.methods:
        lam = _lam_for(args, method)
        lines += [f"## Method: {method} (J lambda = {lam:g})", "",
                  "| lr x | lr | ran epochs | stop reason | best epoch d_F/nu | d_F/nu at best | d_F/nu at epoch 0 | "
                  "best epoch score5 | best epoch forget5 | best epoch A_F | at end | J-argmin epoch | "
                  "J-argmin minus best (d_F/nu) | J-online epoch | J-online minus best (d_F/nu) |", "|---" * 15 + "|"]
        extra = []
        for mult in args.lr_mults:
            tag = "" if mult == 1.0 else f"_x{mult:g}"
            per, infos, used, pl = [], [], [], []
            for s in seeds:
                p = _tune_load(args.out, s, method, f"_toretrain{tag}", with_mia=True)
                ip = os.path.join(args.out, f"seed{s}", f"toretrain_{method}{tag}.json")
                if p is None or not os.path.exists(ip):
                    continue
                info = json.load(open(ip))
                be = _best_epochs(p, spe, lam)
                pl.append(p)
                info["ran"] = (p["n"] - 1) * SNAP_EVERY / spe
                info["end"] = be["dF_nu"][2] >= p["n"] - 3
                per.append(be)
                infos.append(info)
                used.append(s)
                for tgt, (ep, val, _) in be.items():
                    rows.append(dict(method=method, seed=s, lr_mult=mult, lr=info["lr"], reason=info["reason"],
                                     ran_epochs=info["ran"], target=tgt, best_epoch=ep, value=val))
            if not per:
                continue
            ep = lambda t: [b[t][0] for b in per]
            reasons = {}
            for i in infos:
                reasons[i["reason"]] = reasons.get(i["reason"], 0) + 1
            lines.append(
                f"| x{mult:g} | {np.median([i['lr'] for i in infos]):.3g} | {rng_([i['ran'] for i in infos])} | "
                + ", ".join(f"{k} {v}" for k, v in reasons.items()) + f" | {rng_(ep('dF_nu'))} | "
                f"{np.median([b['dF_nu'][1] for b in per]):.2f} | {np.median([b['epoch0_dF_nu'][1] for b in per]):.2f} | "
                f"{rng_(ep('score5'))} | {rng_(ep('forget5')) if 'forget5' in per[0] else 'n/a'} | "
                f"{rng_(ep('A_F'))} | {sum(i['end'] for i in infos)}/{len(infos)} | "
                f"{rng_(ep('J_argmin'))} | {rng_([b['J_argmin'][0] - b['dF_nu'][0] for b in per])} | "
                f"{rng_(ep('J_online'))} | {rng_([b['J_online'][0] - b['dF_nu'][0] for b in per])} |")
            extra += _metric_table(pl, spe, lam, f"{method}, lr x{mult:g}")
        lines += [""] + extra
    open(os.path.join(args.out, "toretrain_results.md"), "w", encoding="utf-8").write("\n".join(lines))
    if rows:
        with open(os.path.join(args.out, "toretrain_results.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print("\n".join(lines))


# ----------------------------------------------------------------------------- tune J (lambda, q) with Optuna
# Works only on saved trajectories (traj_*.npz, premise.json, oracle_mu.npy): CPU, no GPU, no re-unlearning.
# Score of a snapshot k = mean over 5 metrics (gaps to retrain of L_R, L_F, A_R, A_F and d_F/nu) of its
# percentile rank among the snapshots of the same trajectory (0 = best). Scale-free, in [0, 1].
# The validation (L_V, A_V) and test (L_T, A_T) metrics are NOT in the objective: T is the same in every seed, so
# leave-one-seed-out cannot protect it, and V is dropped to cut the weight of the retain/generalisation group.
# Their gaps are only reported (held-out).
# The J parameters are tuned on the OTHER seeds and applied to the held-out seed (leave-one-seed-out), so the
# reported numbers are not fitted to the seed they are measured on. The tuning uses retrain only on tuning seeds;
# the tuned rule itself needs no retrain when applied to a new run.
TUNE_KEYS = ["L_R", "L_F", "L_V", "L_T", "A_R", "A_F", "A_V", "A_T"]
# MIA gaps to retrain (need oracle_refs.npz). They use T (entT, lossT), so like L_T / A_T they are only reported. JS_F is
# not here: probF is not stored in traj_*.npz.
MIA_KEYS = ["mia_eff", "loss_auc", "rmia_auc", "rmia_tpr"]
TUNE_HELDOUT = {"L_V", "A_V", "L_T", "A_T"} | set(MIA_KEYS)  # validation/test metrics: reported, never optimised


def _lam_for(args, method):
    """lambda of J-argmin for the reports: --lam method=value, else tune_params.json (written by --stage tune), else 1."""
    for kv in args.lam or []:
        m, v = kv.split("=")
        if m == method:
            return float(v)
    tp = os.path.join(args.out, "tune_params.json")
    if os.path.exists(tp):
        return float(json.load(open(tp)).get(method, {}).get("Jargmin_lam", 1.0))
    return 1.0


def _tune_load(out, seed, method, tag="", with_mia=False):
    from scipy.stats import rankdata
    d = os.path.join(out, f"seed{seed}")
    tp, pp, mp = (os.path.join(d, n) for n in (f"traj_{method}{tag}.npz", "premise.json", "oracle_mu.npy"))
    if not all(os.path.exists(p) for p in (tp, pp, mp)):
        return None
    t, pr, mu = np.load(tp), json.load(open(pp)), np.load(mp)
    if "oracle_mean" not in pr:
        return None
    G = np.stack([np.abs(t[k] - pr["oracle_mean"][k]) for k in TUNE_KEYS]
                 + [np.abs(t["ell"] - mu).mean(1) / pr["nu"]], 1)  # (n, 9); last column = d_F/nu
    n = len(G)
    P = (rankdata(G, axis=0) - 1) / max(n - 1, 1)
    cols = [i for i, k in enumerate(TUNE_KEYS + ["dF_nu"]) if k not in TUNE_HELDOUT]
    M = None  # (n, 4) |MIA metric - retrain|, offline from the stored per-sample arrays
    rp = os.path.join(d, "oracle_refs.npz")
    need = ("entR", "entF", "entT", "lossT", "lossV", "ell")
    if with_mia and os.path.exists(rp) and "oracle_mia" in pr and all(k in t for k in need):
        refs = {k: list(v) for k, v in np.load(rp).items()}
        M = np.array([[abs(v[k] - pr["oracle_mia"][k]) for k in MIA_KEYS]
                      for v in (mu_metrics(t["ell"][j], t["lossT"][j], t["lossV"][j], t["entR"][j], t["entF"][j],
                                           t["entT"][j], refs) for j in range(n))])
    return dict(n=n, LR=t["L_R"], LF=t["L_F"], LV=t["L_V"], LFpre=pr["LF_pre"], G=G, M=M, score=P[:, cols].mean(1))


def _k_of(rule, p, lam=1.0, q=10):
    n = p["n"]
    if rule == "none":
        return 0
    if rule.startswith("K"):
        return min(int(rule[1:]) // SNAP_EVERY, n - 1)
    if rule == "heldout":
        held = np.where(p["LF"] >= p["LV"])[0]
        return int(held[0]) if len(held) else n - 1
    J = p["LR"] + lam * np.abs(p["LF"] - p["LFpre"])
    return int(np.argmin(J)) if rule == "Jargmin" else j_online(J, q)


def _optuna_J(rule, ps, trials, seed):
    """Minimise the mean score over the tuning trajectories ps. Params: lam (log 1e-2..1e2), q (1..30, online only)."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def obj(trial):
        lam = trial.suggest_float("lam", 1e-2, 1e2, log=True)
        q = trial.suggest_int("q", 1, 30) if rule == "Jonline" else 10
        return float(np.mean([p["score"][_k_of(rule, p, lam, q)] for p in ps]))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.enqueue_trial({"lam": 1.0, **({"q": 10} if rule == "Jonline" else {})})  # start from the default rule
    study.optimize(obj, n_trials=trials)
    return study.best_params


def tune(args, cfg):
    seeds = [s for s in cfg["seeds"] if os.path.isdir(os.path.join(args.out, f"seed{s}"))]
    fixed = ["none"] + [f"K{K}" for K in cfg["fixed_K"]] + ["heldout"]
    names = TUNE_KEYS + ["dF_nu"]
    rows, lines = [], ["# Tune J (lambda, q) with Optuna, leave-one-seed-out", "",
                       f"Optuna TPE, {args.tune_trials} trials per fit. score = mean percentile rank (0 best) of the chosen "
                       "snapshot over 5 metrics (gaps to retrain of L_R, L_F, A_R, A_F and d_F/nu), within its own "
                       "trajectory. L_V, A_V (validation) and L_T, A_T (test) are NOT optimised: they are held-out columns. "
                       "Each seed is scored with parameters tuned on the other seeds only.", ""]
    tpath = os.path.join(args.out, "tune_params.json")
    tparams = json.load(open(tpath)) if os.path.exists(tpath) else {}
    for method in args.methods:
        P = {s: _tune_load(args.out, s, method, with_mia=True) for s in seeds}
        P = {s: p for s, p in P.items() if p is not None}
        if len(P) < 2:
            lines += [f"## {method}: need >= 2 seeds with traj/premise/oracle_mu.npy (found {len(P)}), skipped", ""]
            continue
        mnames = MIA_KEYS if all(p["M"] is not None for p in P.values()) else []
        fold = {}
        for s in P:
            tr = [P[x] for x in P if x != s]
            fold[s] = dict(Jargmin=_optuna_J("Jargmin", tr, args.tune_trials, s),
                           Jonline=_optuna_J("Jonline", tr, args.tune_trials, s))
            p = P[s]
            ks = {r: _k_of(r, p) for r in fixed}
            ks["J_l1 (default)"] = _k_of("Jargmin", p, 1.0)
            ks["Jonline_l1_q10 (default)"] = _k_of("Jonline", p, 1.0, 10)
            ks["J_tuned"] = _k_of("Jargmin", p, fold[s]["Jargmin"]["lam"])
            ks["Jonline_tuned"] = _k_of("Jonline", p, fold[s]["Jonline"]["lam"], fold[s]["Jonline"]["q"])
            ks["best_snapshot (uses retrain, bound)"] = int(np.argmin(p["score"]))
            for r, k in ks.items():
                g = p["G"][k]
                rows.append(dict(method=method, heldout_seed=s, rule=r, k=k * SNAP_EVERY, score=float(p["score"][k]),
                                 gapavg=float(np.mean(g[4:8])), dAT=float(g[7]),
                                 **{"gap_" + n: float(v) for n, v in zip(names, g)},
                                 **{"gap_" + n: float(v) for n, v in zip(mnames, p["M"][k] if mnames else [])}))
        allp = list(P.values())
        full = dict(Jargmin=_optuna_J("Jargmin", allp, args.tune_trials, 99),
                    Jonline=_optuna_J("Jonline", allp, args.tune_trials, 99))
        lines += [f"## Method: {method} (held-out seeds {list(P)})", "",
                  "median over held-out seeds; gaps are abs distance to retrain (dF_nu in units of nu). `none` is epoch 0 = "
                  "the model BEFORE unlearning (theta0). k_hat is in steps; epoch = step / 4. MIA columns "
                  + ("are reported, not optimised." if mnames else "need oracle_refs.npz (re-run --stage train)."), "",
                  "| rule | k_hat | score | " + " | ".join(names + mnames) + " | gapavg |",
                  "|---" * (len(names) + len(mnames) + 4) + "|"]
        mrows = [r for r in rows if r["method"] == method]
        for rule in dict.fromkeys(r["rule"] for r in mrows):
            rr = [r for r in mrows if r["rule"] == rule]
            lines.append(f"| {rule} | " + " | ".join(
                [f"{np.median([r['k'] for r in rr]):.0f}", f"{np.median([r['score'] for r in rr]):.3f}"]
                + [f"{np.median([r['gap_' + n] for r in rr]):.3f}" for n in names + mnames]
                + [f"{np.median([r['gapavg'] for r in rr]):.2f}"]) + " |")
        lines += ["", "Parameters chosen per fold (tuned on the other seeds):", "",
                  "| held-out seed | J-argmin lambda | J-online lambda | J-online q |", "|---|---|---|---|"]
        for s, f in fold.items():
            lines.append(f"| {s} | {f['Jargmin']['lam']:.3g} | {f['Jonline']['lam']:.3g} | {f['Jonline']['q']} |")
        lines += ["", f"Tuned on all seeds (for a new run): J-argmin lambda = {full['Jargmin']['lam']:.3g}; "
                  f"J-online lambda = {full['Jonline']['lam']:.3g}, q = {full['Jonline']['q']}", ""]
        tparams[method] = dict(Jargmin_lam=full["Jargmin"]["lam"], Jonline_lam=full["Jonline"]["lam"],
                               Jonline_q=full["Jonline"]["q"])
    json.dump(tparams, open(tpath, "w"), indent=1)
    open(os.path.join(args.out, "tune_results.md"), "w", encoding="utf-8").write("\n".join(lines))
    if rows:
        with open(os.path.join(args.out, "tune_results.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print("\n".join(lines))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="smoke", choices=list(PRESETS))
    ap.add_argument("--out", default=None)
    ap.add_argument("--data", default="data")
    ap.add_argument("--stage", default="all",
                    choices=["all", "train", "unlearn", "aggregate", "tune", "toretrain", "toretrain_report"])
    ap.add_argument("--lr_mults", type=float, nargs="*", default=[1.0],
                    help="lr multipliers (of the Optuna lr) for --stage toretrain / toretrain_report")
    ap.add_argument("--toretrain_max_epochs", type=int, default=1000,
                    help="--stage toretrain: hard cap on unlearning epochs (1 epoch = 1 pass over F)")
    ap.add_argument("--patience", type=int, default=30,
                    help="--stage toretrain: stop after this many snapshots without a new best gap to retrain")
    ap.add_argument("--tune_trials", type=int, default=100, help="Optuna trials for --stage tune (J lambda, q)")
    ap.add_argument("--lam", nargs="*", default=None,
                    help="J-argmin lambda per method for toretrain_report, e.g. ga=0.074 ft=0.359 (default: tune_params.json, else 1)")
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--methods", nargs="*", default=["ga", "ft", "salun", "scrub"])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--redo_lr", action="store_true", help="with --redo: also redo the lr search")
    ap.add_argument("--redo", action="store_true",
                    help="recompute unlearning trajectories/metrics even if results exist (reuses the saved lr)")
    ap.add_argument("--unlearn_epochs", type=int, default=None, help="MAX unlearning epochs (1 epoch = 1 pass over F)")
    ap.add_argument("--optuna_trials", type=int, default=0,
                    help="if >0, search lr with Optuna (TPE) instead of the descending grid")
    ap.add_argument("--no_early_stop", action="store_true",
                    help="run the full max epochs (full trajectory) instead of stopping when J-online fires")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()
    cfg = dict(PRESETS[args.preset])
    if args.seeds is not None:
        cfg["seeds"] = args.seeds
    if args.unlearn_epochs is not None:
        cfg["unlearn_epochs"] = args.unlearn_epochs
    args.out = args.out or f"runs/{args.preset}"
    os.makedirs(args.out, exist_ok=True)
    if args.stage == "aggregate":
        return aggregate(args, cfg)
    if args.stage == "tune":
        return tune(args, cfg)
    if args.stage == "toretrain_report":
        return toretrain_report(args, cfg)
    dev = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    logf = open(os.path.join(args.out, f"log_gpu{args.gpu}.txt"), "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    log(f"device {dev}, preset {args.preset}, cfg {cfg}")
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    data = Data(args.data, dev, cfg, args.synthetic)
    for seed in cfg["seeds"]:
        run_seed(seed, cfg, data, args, log)
    if args.stage == "all":
        aggregate(args, cfg)


if __name__ == "__main__":
    main()
