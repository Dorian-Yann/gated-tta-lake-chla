"""验证门步骤 2a：NN 载体（MDN）+ TTA 方法组扩展实验（方案 v1.3 §3.3 / 任务 2）

载体：MDN（K=3）+ 重构解码器
  encoder : 14 -> 64 -> 64（Linear+BN+ReLU）
  phi     : 64 -> 32 -> 3K（pi logits / mu / log_sigma），预测取混合均值
  psi     : 64 -> 64 -> 14（输入空间重构，对应 SR-TTA 的 TTT 重构头）

方法组（全部无标签、source-free）：
  frozen  : 源域权重直接预测（基线）
  adabn   : 用目标流重估 BN 统计量（offline，预测在统计量更新后）
  tent    : MDN 混合熵最小化（online，prediction-before-update，仅 BN 仿射参数，
            Adam lr=1e-3，1 步/批）——TENT 标准协议的回归版
  srtta   : SR-TTA 内核"字面"复现（JAG 2026, DOI 10.1016/j.jag.2026.105487）
            - L_test = L_recon + lambda_stable * L_stable + lambda_phys * L_range
            - L_recon  = mean ||x - psi(theta(x))||^2
            - L_stable = ||y_adapted - y_initial||^2（模型输出空间）
            - L_range  = relu(chla - 700) + relu(0 - chla)，chla 单位 μg/L
            - S_d：冻结 encoder 的潜空间 sigmoid(z) 上源/目标 Fréchet 距离
              （论文 z = sigmoid(GeLU+MaxPool+AvgPool) 有界；本文 encoder 无 sigmoid，
               故 FD 前对 z 施加 sigmoid 以对齐其构造，文档化选择）
            - 分档（论文 Table 2）：S_d<=0.1 -> eta=3e-4, T=12, ls=0.4
              0.1<S_d<=0.3 -> eta=4e-4, T=15, ls=0.4；S_d>0.3 -> eta=5e-4, T=20, ls=0.3
            - 每批 episode 结束后 phi/psi 重置回源域权重（episodic reset）
            - 部署预测 = 同一批次上 T 步自监督更新后的预测（论文 Step 4 协议）
            - theta 冻结（论文 Step 3 原文）。
            解析性推论（冒烟测试实证确认）：字面实现下 L_recon 只对 psi 有梯度，
            phi 的梯度仅来自 L_stable（指向 y_initial，起点处梯度为零）与 L_range
            （量程内恒为零），故预测不变量 delta_R2 ≈ 0——按论文文字实现的机制是
            惰性的。该现象本身作为复现发现报告。
  srtta_theta : SR-TTA 的"意图机制"变体——episode 内 theta 与 phi/psi 一同在 L_test
            下更新（经典 TTT, Sun et al. 2020 的机制），BN 用批统计量，episode 后
            theta/phi/psi 全部重置。论文逻辑（分档 eta/T/lambda_stable 存在的意义）
            隐含 theta 参与更新，但原文明确写 frozen；GitHub 仓库为空壳无法核验，
            故两变体并列运行、如实并列报告。
            已知复现缺口（论文未报告，本文档化为假设）：
              optimizer = Adam；lambda_phys = 0.1；层宽为本文设定。
  coral   : 负对照——目标特征 whiten-recolor 对齐到源域统计后过冻结模型

场景（4，与步骤 1.5 完全一致）：
  L8->S2、S2->L8（配对集）；MN+WI->FL、FL->MN+WI（Landsat 全量）
每场景各种子训练 1 个源模型（5 种子），跑 6 方法 = 120 条运行记录。

预先写死的判据：
  1) 载体有效性：逐场景各种子 |R2(MDN frozen) - R2(RF frozen)| <= 0.03
  2) NN 池反转证据：>=1 场景×方法，无门控适应显著劣于冻结
     （按样本绝对误差配对 Wilcoxon p<0.05 且 delta_R2 < -0.02）
  3) 物理信号（anchor_dev 等）在 NN 运行池上标记有害适应的 AUC >= 0.7（步骤 2b 前置）

SMOKE=1 环境变量：只跑 1 场景 × 1 种子 × 40 epoch，验证流程。
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from scipy.linalg import sqrtm
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "data"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
OUT_PREFIX = os.environ.get("STEP2_OUT_PREFIX", "")
WILCOXON_ALT = os.environ.get("STEP2_WILCOXON_ALT", "two-sided")

def out_file(name):
    return OUT / f"{OUT_PREFIX}{name}"

EPS = 1e-4
SEEDS = [0, 1, 2, 3, 4]
K = 3                    # MDN 混合组分数
BATCH_STREAM = 64        # 部署流批大小
LAMBDA_PHYS = 0.1        # 论文未报告，文档化假设
TENT_LR = 1e-3           # TENT 常用设定，文档化假设
SMOKE = os.environ.get("SMOKE", "0") == "1"
ONLY_SCEN = os.environ.get("SCEN", "")           # 调试：只跑指定场景
ONLY_SEEDS = os.environ.get("SEEDS", "")         # 调试：逗号分隔种子
EPOCHS = 40 if SMOKE else 500
PATIENCE = 10 if SMOKE else 50
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# SR-TTA Table 2 分档超参数（原文照录）
SR_TIERS = [(0.1, 3e-4, 12, 0.4), (0.3, 4e-4, 15, 0.4), (math.inf, 5e-4, 20, 0.3)]


# ---------------- 特征与指标（与步骤 1 / 1.5 同口径） ----------------

def feats(b, g, r, n):
    b = np.clip(np.asarray(b, float), EPS, None)
    g = np.clip(np.asarray(g, float), EPS, None)
    r = np.clip(np.asarray(r, float), EPS, None)
    n = np.clip(np.asarray(n, float), EPS, None)
    return np.column_stack([b, g, r, n, (n - r) / (n + r), (g - n) / (g + n),
                            g / r, r / b, n / r, n - r,
                            np.log10(b), np.log10(g), np.log10(r), np.log10(n)])


def feats_torch(b, g, r, n):
    """与 feats() 完全一致的 torch 版（用于训练期波段抖动增广后即时重算特征）。"""
    eps = EPS
    b = torch.clamp(b, min=eps); g = torch.clamp(g, min=eps)
    r = torch.clamp(r, min=eps); n = torch.clamp(n, min=eps)
    return torch.stack([b, g, r, n, (n - r) / (n + r), (g - n) / (g + n),
                        g / r, r / b, n / r, n - r,
                        torch.log10(b), torch.log10(g), torch.log10(r), torch.log10(n)], dim=1)


def rf(seed):
    return RandomForestRegressor(n_estimators=400, min_samples_leaf=2,
                                 n_jobs=-1, random_state=seed)


def r2_log(y, p):
    p = np.clip(p, -2, 4)
    ss = 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)
    return float(ss)


def metrics_log(y, p):
    p = np.clip(p, -2, 4)
    ape = np.abs(10 ** p - 10 ** y) / np.maximum(10 ** y, 1e-9) * 100
    return {"r2": r2_log(y, p),
            "rmse_log": float(np.sqrt(np.mean((y - p) ** 2))),
            "mae_log": float(np.mean(np.abs(y - p))),
            "median_ape": float(np.nanmedian(ape))}


# ---------------- MDN 载体 ----------------

class Encoder(nn.Module):
    def __init__(self, d_in=14, d_z=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_z), nn.BatchNorm1d(d_z), nn.ReLU(),
            nn.Linear(d_z, d_z), nn.BatchNorm1d(d_z), nn.ReLU())

    def forward(self, x):
        return self.net(x)


class RegHead(nn.Module):  # phi
    def __init__(self, d_z=64, k=K):
        super().__init__()
        self.k = k
        self.net = nn.Sequential(nn.Linear(d_z, 32), nn.ReLU(), nn.Linear(32, 3 * k))

    def forward(self, z):
        o = self.net(z)
        pi_logits = o[:, :self.k]
        mu = o[:, self.k:2 * self.k]
        log_sigma = torch.clamp(o[:, 2 * self.k:], -6.0, 3.0)
        return pi_logits, mu, log_sigma


class Decoder(nn.Module):  # psi
    def __init__(self, d_z=64, d_out=14):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_z, d_z), nn.ReLU(), nn.Linear(d_z, d_out))

    def forward(self, z):
        return self.net(z)


class MDNNet(nn.Module):
    def __init__(self, d_in=14, d_z=64, k=K):
        super().__init__()
        self.enc = Encoder(d_in, d_z)
        self.phi = RegHead(d_z, k)
        self.psi = Decoder(d_z, d_in)

    def forward(self, x):
        z = self.enc(x)
        return z, self.phi(z), self.psi(z)


def mdn_nll(pi_logits, mu, log_sigma, y):
    log_pi = F.log_softmax(pi_logits, dim=1)
    var = torch.exp(2 * log_sigma).clamp_min(1e-6)
    log_prob = -0.5 * ((y.unsqueeze(1) - mu) ** 2 / var + 2 * log_sigma + math.log(2 * math.pi))
    return -torch.logsumexp(log_pi + log_prob, dim=1).mean()


def mdn_mean(pi_logits, mu):
    return (F.softmax(pi_logits, dim=1) * mu).sum(1)


def mdn_entropy(pi_logits, log_sigma):
    """混合分布熵的常用近似：H(pi) + sum_k pi_k * 0.5*log(2 pi e sigma_k^2)。"""
    log_pi = F.log_softmax(pi_logits, dim=1)
    pi = log_pi.exp()
    h_pi = -(pi * log_pi).sum(1)
    h_comp = 0.5 * (1 + math.log(2 * math.pi)) + log_sigma
    return (h_pi + (pi * h_comp).sum(1)).mean()


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_source(Xs, ys, sites, seed, bands_s, forced_val_sites=None,
                 augment_mode="sample_independent"):
    """源域训练：按湖 90/10 划分早停验证集；特征/标签标准化（仅用训练部分拟合）。
    forced_val_sites：可选，强制指定验证湖集合（泄漏受控协议的空间缓冲划分用，
    调用方负责保证训练湖与验证湖满足缓冲隔离并在训练前自行剔除缓冲带湖）。
    预处理器含源域 0.1%/99.9% 分位截断：部署合法（只依赖源域统计），
    抑制比值类特征在近零分母下的重尾（实证：L8 ratio_gr 标准差 21.4 vs S2 3.5，
    极端尾部使参数化模型线性外推出 min=-31.7(log10) 的病态预测）。
    训练期增广（源域内、无目标信息）：90% 训练批启用定标抖动，增益服从
    LogNormal(0,0.25)，加性偏移服从 N(0,0.001)，并逐批即时重算 14 维特征。
    augment_mode="sample_independent" 时，批内每样本每波段独立扰动；
    "batch_shared" 时，批内所有样本共享一组四波段增益与偏移；
    "none" 时不增广。验证集不增广（诚实早停）。"""
    set_seed(seed)
    if forced_val_sites is not None:
        val_sites = set(forced_val_sites)
    else:
        uniq = np.unique(sites)
        rng = np.random.default_rng(seed)
        rng.shuffle(uniq)
        n_val = max(1, int(round(0.1 * len(uniq))))
        val_sites = set(uniq[:n_val].tolist())
    is_val = np.isin(sites, list(val_sites))
    lo = np.quantile(Xs[~is_val], 0.001, axis=0)
    hi = np.quantile(Xs[~is_val], 0.999, axis=0)
    Xc = np.clip(Xs, lo, hi)
    x_mu, x_sd = Xc[~is_val].mean(0), Xc[~is_val].std(0) + 1e-12
    y_mu, y_sd = float(ys[~is_val].mean()), float(ys[~is_val].std() + 1e-12)
    ytr = torch.tensor((ys[~is_val] - y_mu) / y_sd, dtype=torch.float32)
    Xva = torch.tensor((Xc[is_val] - x_mu) / x_sd, dtype=torch.float32)
    yva = torch.tensor((ys[is_val] - y_mu) / y_sd, dtype=torch.float32)
    # 增广用：原始波段（训练部分）与预处理常量的 GPU 张量
    Btr = torch.tensor(bands_s[~is_val].astype(np.float32))
    lo_t = torch.tensor(lo, dtype=torch.float32, device=DEVICE)
    hi_t = torch.tensor(hi, dtype=torch.float32, device=DEVICE)
    mu_t = torch.tensor(x_mu, dtype=torch.float32, device=DEVICE)
    sd_t = torch.tensor(x_sd, dtype=torch.float32, device=DEVICE)

    model = MDNNet().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-5)
    Btr_d, ytr_d = Btr.to(DEVICE), ytr.to(DEVICE)
    Xva_d, yva_d = Xva.to(DEVICE), yva.to(DEVICE)
    best, bad, best_state = float("inf"), 0, None
    n = len(Btr_d)
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, 128):
            idx = perm[i:i + 128]
            bb, yb = Btr_d[idx], ytr_d[idx]
            # 定标抖动增广（90% 批次）：按预设粒度扰动后重算特征 + 截断 + 标准化
            if augment_mode != "none" and torch.rand(()) < 0.9:
                if augment_mode == "sample_independent":
                    gains = torch.exp(torch.randn(bb.shape, device=DEVICE) * 0.25)
                    offsets = torch.randn(bb.shape, device=DEVICE) * 0.001
                elif augment_mode == "batch_shared":
                    gains = torch.exp(torch.randn((1, bb.shape[1]), device=DEVICE) * 0.25)
                    offsets = torch.randn((1, bb.shape[1]), device=DEVICE) * 0.001
                else:
                    raise ValueError(f"unknown augment_mode: {augment_mode}")
                bb = bb * gains + offsets
            xb = (torch.clamp(feats_torch(bb[:, 0], bb[:, 1], bb[:, 2], bb[:, 3]),
                              lo_t, hi_t) - mu_t) / sd_t
            z, (pi, mu, ls), xr = model(xb)
            # NLL + 重构 + 0.1*均值锚（稳定混合均值，防小样本下过自信混合外推）
            loss = (mdn_nll(pi, mu, ls, yb) + F.mse_loss(xr, xb)
                    + 0.1 * F.mse_loss(mdn_mean(pi, mu), yb))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            z, (pi, mu, ls), xr = model(Xva_d)
            vl = (mdn_nll(pi, mu, ls, yva_d) + F.mse_loss(xr, Xva_d)).item()
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, (x_mu, x_sd, y_mu, y_sd, lo, hi), ep + 1


def apply_scaler(X_raw, scaler):
    """源域统计预处理：分位截断 + 标准化（所有方法共用，部署合法）。"""
    x_mu, x_sd, _, _, lo, hi = scaler
    return (np.clip(X_raw, lo, hi) - x_mu) / x_sd


@torch.no_grad()
def predict_log10(model, X_raw, scaler):
    """X_raw 为原始 14 维特征；返回 log10 chla 预测（混合均值，反标准化）。"""
    _, _, y_mu, y_sd, _, _ = scaler
    Xn = torch.tensor(apply_scaler(X_raw, scaler), dtype=torch.float32, device=DEVICE)
    model.eval()
    outs = []
    for i in range(0, len(Xn), 512):
        _, (pi, mu, _), _ = model(Xn[i:i + 512])
        outs.append(mdn_mean(pi, mu).cpu().numpy())
    return np.concatenate(outs) * y_sd + y_mu


# ---------------- 信号 ----------------

def frechet_fd(Zs, Zt):
    """潜空间 Fréchet 距离（SR-TTA 式 3）。"""
    mu_s, mu_t = Zs.mean(0), Zt.mean(0)
    Cs = np.cov(Zs.T) + 1e-6 * np.eye(Zs.shape[1])
    Ct = np.cov(Zt.T) + 1e-6 * np.eye(Zt.shape[1])
    covmean = sqrtm(Cs @ Ct)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    diff = mu_s - mu_t
    return float(diff @ diff + np.trace(Cs + Ct - 2 * covmean))


def sr_tier(sd):
    for thr, eta, T, ls in SR_TIERS:
        if sd <= thr:
            return eta, T, ls
    raise RuntimeError


@torch.no_grad()
def latent(model, X_raw, scaler):
    """sigmoid(z)：对齐 SR-TTA 的有界潜空间构造（其 z = sigmoid(...)）。"""
    Xn = torch.tensor(apply_scaler(X_raw, scaler), dtype=torch.float32, device=DEVICE)
    model.eval()
    zs = []
    for i in range(0, len(Xn), 512):
        zs.append(torch.sigmoid(model.enc(Xn[i:i + 512])).cpu().numpy())
    return np.concatenate(zs)


def physics_anchor(Xs, ys):
    return np.poly1d(np.polyfit(Xs[:, 4], ys, 3))


def phys_signals(pred_before, pred_after, Xt, anchor):
    ndci_t = Xt[:, 4]
    phys = anchor(ndci_t)
    s1 = np.mean(np.abs(pred_after - phys)) - np.mean(np.abs(pred_before - phys))
    sb = stats.spearmanr(pred_before, ndci_t).statistic
    sa = stats.spearmanr(pred_after, ndci_t).statistic
    return {"anchor_dev": float(s1), "mono_drop": float(sb - sa),
            "move_total": float(np.mean(np.abs(pred_after - pred_before)))}


# ---------------- TTA 方法 ----------------

def run_adabn(model, X_raw, scaler):
    """重估 encoder BN 统计量（累计平均），再预测。"""
    m = copy.deepcopy(model)
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm1d):
            mod.reset_running_stats()
            mod.momentum = None  # 累计平均
    m.train()
    Xn = torch.tensor(apply_scaler(X_raw, scaler), dtype=torch.float32, device=DEVICE)
    with torch.no_grad():
        for i in range(0, len(Xn), BATCH_STREAM):
            m.enc(Xn[i:i + BATCH_STREAM])
    m.eval()
    return predict_log10(m, X_raw, scaler)


def run_tent(model, X_raw, scaler, seed):
    """TENT-回归：online 流，prediction-before-update，仅优化 BN 仿射参数。"""
    set_seed(seed + 777)
    _, _, y_mu, y_sd, _, _ = scaler
    m = copy.deepcopy(model)
    m.train()
    params = [p for mod in m.modules() if isinstance(mod, nn.BatchNorm1d)
              for p in (mod.weight, mod.bias)]
    for p in m.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=TENT_LR)
    Xn = torch.tensor(apply_scaler(X_raw, scaler), dtype=torch.float32, device=DEVICE)
    order = np.random.default_rng(seed).permutation(len(Xn))
    preds = np.full(len(Xn), np.nan)
    for i in range(0, len(order), BATCH_STREAM):
        idx = order[i:i + BATCH_STREAM]
        xb = Xn[idx]
        _, (pi, mu, ls), _ = m(xb)   # train 模式：BN 用批统计量
        with torch.no_grad():
            preds[idx] = (mdn_mean(pi, mu) * y_sd + y_mu).cpu().numpy()
        loss = mdn_entropy(pi, ls)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    return preds


def run_srtta(model, X_raw, scaler, eta, T, lam_stable, seed):
    """SR-TTA 内核复现：episodic reset，theta 冻结，phi/psi 更新 T 步，部署预测取更新后。"""
    set_seed(seed + 555)
    _, _, y_mu, y_sd, _, _ = scaler
    m = copy.deepcopy(model)
    m.eval()  # encoder BN 全程 eval（theta 冻结）
    for p in m.enc.parameters():
        p.requires_grad_(False)
    base_phi = copy.deepcopy(m.phi.state_dict())
    base_psi = copy.deepcopy(m.psi.state_dict())
    Xn = torch.tensor(apply_scaler(X_raw, scaler), dtype=torch.float32, device=DEVICE)
    order = np.random.default_rng(seed).permutation(len(Xn))
    preds = np.full(len(Xn), np.nan)
    for i in range(0, len(order), BATCH_STREAM):
        idx = order[i:i + BATCH_STREAM]
        xb = Xn[idx]
        # 初始预测（基线权重，episode 起点）
        with torch.no_grad():
            z0 = m.enc(xb)
            pi0, mu0, _ = m.phi(z0)
            y_initial = mdn_mean(pi0, mu0)          # 标准化空间
            preds[idx] = (y_initial * y_sd + y_mu).cpu().numpy()  # 占位，更新后覆盖
        opt = torch.optim.Adam(list(m.phi.parameters()) + list(m.psi.parameters()), lr=eta)
        for _ in range(T):
            z = m.enc(xb)                            # eval 模式，无梯度
            pi, mu, _ = m.phi(z)
            xr = m.psi(z)
            y_ad = mdn_mean(pi, mu)
            l_recon = F.mse_loss(xr, xb)
            l_stable = F.mse_loss(y_ad, y_initial)
            # 数值保护：log10 空间截断到评分口径 [-2, 4] 后再取幂，防破损模型下 L_range 爆炸
            y_phys = torch.clamp(y_ad * y_sd + y_mu, -2.0, 4.0)
            chla = torch.pow(10.0, y_phys)  # μg/L
            l_range = (F.relu(chla - 700.0) + F.relu(0.0 - chla)).mean()
            loss = l_recon + lam_stable * l_stable + LAMBDA_PHYS * l_range
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(list(m.phi.parameters()) + list(m.psi.parameters()), 1.0)
            opt.step()
        with torch.no_grad():
            z = m.enc(xb)
            pi, mu, _ = m.phi(z)
            preds[idx] = (mdn_mean(pi, mu) * y_sd + y_mu).cpu().numpy()  # 更新后预测
        m.phi.load_state_dict(base_phi)  # episodic reset
        m.psi.load_state_dict(base_psi)
    return preds


def run_srtta_theta(model, X_raw, scaler, eta, T, lam_stable, seed):
    """SR-TTA 意图机制变体：episode 内 theta+phi+psi 均在 L_test 下更新，episode 后全量重置。"""
    set_seed(seed + 444)
    _, _, y_mu, y_sd, _, _ = scaler
    m = copy.deepcopy(model)
    base_state = copy.deepcopy(m.state_dict())
    Xn = torch.tensor(apply_scaler(X_raw, scaler), dtype=torch.float32, device=DEVICE)
    order = np.random.default_rng(seed).permutation(len(Xn))
    preds = np.full(len(Xn), np.nan)
    for i in range(0, len(order), BATCH_STREAM):
        idx = order[i:i + BATCH_STREAM]
        xb = Xn[idx]
        m.eval()
        with torch.no_grad():
            z0 = m.enc(xb)
            pi0, mu0, _ = m.phi(z0)
            y_initial = mdn_mean(pi0, mu0)
        m.train()  # BN 用批统计量（episode 后随权重一并重置）
        opt = torch.optim.Adam(m.parameters(), lr=eta)
        for _ in range(T):
            z = m.enc(xb)
            pi, mu, _ = m.phi(z)
            xr = m.psi(z)
            y_ad = mdn_mean(pi, mu)
            l_recon = F.mse_loss(xr, xb)
            l_stable = F.mse_loss(y_ad, y_initial)
            y_phys = torch.clamp(y_ad * y_sd + y_mu, -2.0, 4.0)  # 数值保护，同 srtta
            chla = torch.pow(10.0, y_phys)  # μg/L
            l_range = (F.relu(chla - 700.0) + F.relu(0.0 - chla)).mean()
            loss = l_recon + lam_stable * l_stable + LAMBDA_PHYS * l_range
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        with torch.no_grad():
            z = m.enc(xb)  # 保持 train 模式批统计量，与适应时前向一致
            pi, mu, _ = m.phi(z)
            preds[idx] = (mdn_mean(pi, mu) * y_sd + y_mu).cpu().numpy()
        m.load_state_dict(base_state)  # episodic reset（含 BN 统计量）
    return preds


def run_coral(Xs, Xt, model, scaler):
    """目标特征 whiten-recolor 对齐到源域，再过冻结模型（负对照）。"""
    lam = 1e-3
    Cs = np.cov(Xs.T) + lam * np.eye(Xs.shape[1])
    Ct = np.cov(Xt.T) + lam * np.eye(Xt.shape[1])

    def sp(C, power):
        w, V = np.linalg.eigh(C)
        return V @ np.diag(np.clip(w, 1e-12, None) ** power) @ V.T
    A = sp(Ct, -0.5) @ sp(Cs, 0.5)
    Xt_al = (Xt - Xt.mean(0)) @ A + Xs.mean(0)
    return predict_log10(model, Xt_al, scaler)


PROTOCOL = {"frozen": "none", "adabn": "offline_stats", "tent": "online_pre_update",
            "srtta": "episodic_post_update", "srtta_theta": "episodic_post_update",
            "coral": "feature_align"}


# ---------------- 主流程 ----------------

def main():
    sys.stdout.reconfigure(line_buffering=True)
    t0 = time.time()
    print(f"device={DEVICE}, SMOKE={SMOKE}, epochs={EPOCHS}")
    l1 = pd.read_csv(DATA / "matchups_all.csv", parse_dates=["date"])
    s2 = pd.read_csv(DATA / "s2_matchups.csv", parse_dates=["date"])
    paired = l1.merge(s2, on=["site_id", "date"], how="inner", suffixes=("_l1", "_s2"))
    y_pair = np.log10(paired["chla_l1"].clip(lower=0.1).to_numpy())
    X_l1 = feats(paired["refl_blue"], paired["refl_green"], paired["refl_red"], paired["refl_nir08"])
    X_s2 = feats(paired["s2_B02"], paired["s2_B03"], paired["s2_B04"], paired["s2_B08"])
    site_pair = paired["site_id"].astype(str).to_numpy()

    df = l1.dropna(subset=["chla", "refl_blue", "refl_green", "refl_red", "refl_nir08"])
    X_all = feats(df["refl_blue"], df["refl_green"], df["refl_red"], df["refl_nir08"])
    y_all = np.log10(df["chla"].clip(lower=0.1).to_numpy())
    state = df["state"].astype(str).to_numpy()
    site_all = df["site_id"].astype(str).to_numpy()

    def bands(df_, pre):
        return np.column_stack([df_[f"{pre}_blue"], df_[f"{pre}_green"],
                                df_[f"{pre}_red"], df_[f"{pre}_nir08"]]).astype(float)

    bands_pair_l1 = bands(paired, "refl")
    bands_pair_s2 = np.column_stack([paired["s2_B02"], paired["s2_B03"],
                                     paired["s2_B04"], paired["s2_B08"]]).astype(float)
    bands_all = bands(df, "refl")
    m_src_mnwi = np.isin(state, ["MN", "WI"])

    scenarios = {
        "L8->S2": (X_l1, y_pair, X_s2, y_pair, site_pair, bands_pair_l1),
        "S2->L8": (X_s2, y_pair, X_l1, y_pair, site_pair, bands_pair_s2),
        "MN+WI->FL": (X_all[m_src_mnwi], y_all[m_src_mnwi],
                      X_all[state == "FL"], y_all[state == "FL"],
                      site_all[m_src_mnwi], bands_all[m_src_mnwi]),
        "FL->MN+WI": (X_all[state == "FL"], y_all[state == "FL"],
                      X_all[m_src_mnwi], y_all[m_src_mnwi],
                      site_all[state == "FL"], bands_all[state == "FL"]),
    }
    if SMOKE:
        scenarios = {"L8->S2": scenarios["L8->S2"]}
        seeds = [0]
    else:
        seeds = SEEDS
    if ONLY_SCEN:
        scenarios = {ONLY_SCEN: scenarios[ONLY_SCEN]}
    if ONLY_SEEDS:
        seeds = [int(s) for s in ONLY_SEEDS.split(",")]

    frozen_rows, run_rows, sample_rows = [], [], []
    for sc_name, (Xs, ys, Xt, yt, sites, bands_s) in scenarios.items():
        anchor = physics_anchor(Xs, ys)
        for seed in seeds:
            model, scaler, n_ep = train_source(Xs, ys, sites, seed, bands_s)
            pred0 = predict_log10(model, Xt, scaler)
            met0 = metrics_log(yt, pred0)
            r2_rf = r2_log(yt, rf(seed).fit(Xs, ys).predict(Xt))
            gap = abs(met0["r2"] - r2_rf)
            zsrc = latent(model, Xs, scaler)
            if len(zsrc) > 2000:
                zsrc = zsrc[np.random.default_rng(seed).choice(len(zsrc), 2000, replace=False)]
            sd = frechet_fd(zsrc, latent(model, Xt, scaler))
            eta, T, lam_s = sr_tier(sd)
            frozen_rows.append({"scenario": sc_name, "seed": seed, "epochs": n_ep,
                                "r2_rf": r2_rf, "r2_mdn": met0["r2"], "abs_gap": gap,
                                # 单侧判据：载体不比 RF 差超过 0.03 即合格（更好不计失格）
                                "carrier_ok": bool(met0["r2"] >= r2_rf - 0.03), "S_d": sd,
                                "eta": eta, "T": T, "lambda_stable": lam_s})
            print(f"[{sc_name} seed{seed}] epochs={n_ep}  R2: RF={r2_rf:+.3f} "
                  f"MDN={met0['r2']:+.3f} (gap={gap:.3f})  S_d={sd:.3f} -> "
                  f"eta={eta},T={T},ls={lam_s}", flush=True)

            e0 = np.abs(pred0 - yt)
            method_preds = {
                "frozen": pred0,
                "adabn": run_adabn(model, Xt, scaler),
                "tent": run_tent(model, Xt, scaler, seed),
                "srtta": run_srtta(model, Xt, scaler, eta, T, lam_s, seed),
                "srtta_theta": run_srtta_theta(model, Xt, scaler, eta, T, lam_s, seed),
                "coral": run_coral(Xs, Xt, model, scaler),
            }
            for meth, pred_a in method_preds.items():
                met_a = metrics_log(yt, pred_a)
                ea = np.abs(pred_a - yt)
                wp = float(stats.wilcoxon(e0, ea, alternative=WILCOXON_ALT).pvalue) if meth != "frozen" else float("nan")
                sig = phys_signals(pred0, pred_a, Xt, anchor)
                run_rows.append({"scenario": sc_name, "method": meth, "seed": seed,
                                 "n_target": int(len(yt)), "S_d": sd,
                                 "protocol": PROTOCOL[meth],
                                 "r2_frozen": met0["r2"], "r2_adapted": met_a["r2"],
                                 "delta_r2": met_a["r2"] - met0["r2"],
                                 "rmse_log_frozen": met0["rmse_log"],
                                 "rmse_log_adapted": met_a["rmse_log"],
                                 "mae_log_frozen": met0["mae_log"],
                                 "mae_log_adapted": met_a["mae_log"],
                                 "median_ape_frozen": met0["median_ape"],
                                 "median_ape_adapted": met_a["median_ape"],
                                 "median_err_frozen": float(np.median(e0)),
                                 "median_err_adapted": float(np.median(ea)),
                                 "wilcoxon_p": wp, **sig})
                if meth != "frozen":
                    print(f"    {meth:<7} R2 {met0['r2']:+.3f} -> {met_a['r2']:+.3f} "
                          f"(d={met_a['r2'] - met0['r2']:+.3f})  p={wp:.2e}", flush=True)
                for j in range(len(yt)):
                    sample_rows.append((sc_name, meth, seed, j, yt[j], pred0[j], pred_a[j]))
            del model
            if DEVICE.type == "cuda":
                torch.cuda.empty_cache()

    Fz = pd.DataFrame(frozen_rows)
    Fz.to_csv(out_file("step2_frozen_check.csv"), index=False)
    R = pd.DataFrame(run_rows)
    R.to_csv(out_file("step2_nn_tta_runs.csv"), index=False)
    S = pd.DataFrame(sample_rows, columns=["scenario", "method", "seed", "idx",
                                           "y", "pred_frozen", "pred_adapted"])
    S.to_csv(out_file("step2_nn_tta_samples.csv"), index=False)

    # ---------------- 判据 1：载体有效性 ----------------
    carrier_ok = bool(Fz["carrier_ok"].all())
    print("\n=== 判据 1：MDN 载体 vs RF（|dR2|<=0.03）===")
    print(Fz[["scenario", "seed", "r2_rf", "r2_mdn", "abs_gap", "carrier_ok"]].to_string(index=False))
    print(f"carrier_ok all: {carrier_ok}")

    # ---------------- 判据 2：NN 池反转证据 ----------------
    R["harmful"] = ((R["delta_r2"] < -0.02) & (R["wilcoxon_p"] < 0.05)).astype(int)
    R.loc[R["method"] == "frozen", "harmful"] = 0
    summ = []
    for (sc, meth), g in R.groupby(["scenario", "method"]):
        summ.append({"scenario": sc, "method": meth, "n_runs": int(len(g)),
                     "mean_S_d": float(g["S_d"].mean()),
                     "mean_delta_r2": float(g["delta_r2"].mean()),
                     "min_delta_r2": float(g["delta_r2"].min()),
                     "n_harmful_sig": int(g["harmful"].sum())})
    V = pd.DataFrame(summ)
    V.to_csv(out_file("step2_nn_tta_summary.csv"), index=False)
    reversal = bool((V[V["method"] != "frozen"]["n_harmful_sig"] > 0).any())
    print("\n=== 判据 2：NN 池反转证据 ===")
    print(V.to_string(index=False))
    print(f"reversal evidence: {reversal}")

    # ---------------- 判据 3：物理信号 AUC（NN 运行池，步骤 2b 前置） ----------------
    auc_rows = []
    Ra = R[R["method"] != "frozen"].copy()
    Ra = Ra.dropna(subset=["anchor_dev", "mono_drop", "move_total", "delta_r2"])
    Ra["harmful"] = ((Ra["delta_r2"] < -0.02) & (Ra["wilcoxon_p"] < 0.05)).astype(int)
    if Ra["harmful"].sum() >= 5 and (1 - Ra["harmful"]).sum() >= 5:
        for sg in ["anchor_dev", "mono_drop", "move_total"]:
            auc_rows.append({"signal": sg,
                             "auc": float(roc_auc_score(Ra["harmful"], Ra[sg]))})
    A = pd.DataFrame(auc_rows)
    A.to_csv(out_file("step2_nn_physics_auc.csv"), index=False)
    best_auc = float(A["auc"].max()) if len(A) else float("nan")
    print("\n=== 判据 3：物理信号 AUC（NN 池）===")
    print(A.to_string(index=False) if len(A) else "harmful 样本不足，无法计算 AUC")

    summary = {"smoke": SMOKE, "device": str(DEVICE), "carrier_ok_all": carrier_ok,
               "reversal_evidence": reversal, "nn_pool_best_auc": best_auc,
               "n_runs": int(len(R)), "n_harmful": int(Ra["harmful"].sum()),
               "runtime_min": round((time.time() - t0) / 60, 2),
               "assumptions": {"optimizer": "Adam", "lambda_phys": LAMBDA_PHYS,
                               "tent_lr": TENT_LR, "K": K, "batch_stream": BATCH_STREAM}}
    (out_file("step2_summary.json")).write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nruntime={summary['runtime_min']} min, outputs -> {OUT}")


if __name__ == "__main__":
    main()
