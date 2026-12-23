# step18_uncertainty_audit.py — R1-M1 对照实验：
# MDN 原生预测不确定度作为段级审计信号，与两信号合取在同一协议同一 20 段上对照。
# 复用 variants 的 load_data("baseline")/buffered_val_split 与 step2 的训练，
# 保证划分、种子、批序与门控主结果（step4）完全一致；本脚本不修改任何既有产物。
import sys, time, pathlib
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import step2_nn_tta as s2
from step18_variants import load_data, SEEDS
from step4_protocol import buffered_val_split
from step3_gate import BATCH

DEVICE = s2.DEVICE
OUT = pathlib.Path("results")


@torch.no_grad()
def batch_pred_var(model, X_raw, scaler):
    """部署批每样本的预测总方差（log10 空间）：
    Var = sum_k pi_k*(sigma_k^2 + mu_k^2) - (sum_k pi_k*mu_k)^2，乘 y_sd^2 还原。"""
    _, _, y_mu, y_sd, _, _ = scaler
    Xn = torch.tensor(s2.apply_scaler(X_raw, scaler), dtype=torch.float32, device=DEVICE)
    model.eval()
    _, (pi, mu, ls), _ = model(Xn)
    pi = torch.softmax(pi, dim=1)
    sig2 = torch.exp(2 * ls)
    mean = (pi * mu).sum(1)
    var = (pi * (sig2 + mu ** 2)).sum(1) - mean ** 2
    return (var * y_sd ** 2).cpu().numpy()


def main():
    t0 = time.time()
    scenarios, coord = load_data("baseline")
    slat, slon = coord["lat"], coord["lon"]
    seg_rows, batch_rows = [], []
    for sc, (Xs, ys, Xt, yt, sites_s, bands_s, bands_t, sites_t, dates_t) in scenarios.items():
        for seed in SEEDS:
            val_sites, drop_sites = buffered_val_split(sites_s, slat, slon, seed)
            keep = ~np.isin(sites_s, list(drop_sites))
            model, scaler, n_ep = s2.train_source(Xs[keep], ys[keep], sites_s[keep],
                                                  seed, bands_s[keep],
                                                  forced_val_sites=val_sites)
            is_val = np.isin(sites_s[keep], list(val_sites))
            # 源验证集基线方差（归一化用）
            var_val = batch_pred_var(model, Xs[keep][is_val], scaler)
            var_src_med = float(np.median(var_val))
            # 部署流（baseline 文件序，与 step4 相同）
            n_t = len(Xt)
            bidx = [np.arange(n_t)[i:i + BATCH] for i in range(0, n_t, BATCH)]
            unc_mean_batches, unc_p90_batches = [], []
            for bi, idx in enumerate(bidx):
                v = batch_pred_var(model, Xt[idx], scaler)
                unc_mean_batches.append(float(v.mean()))
                unc_p90_batches.append(float(np.quantile(v, 0.9)))
                batch_rows.append({"scenario": sc, "seed": seed, "batch": bi,
                                   "unc_mean": float(v.mean()),
                                   "unc_p90": float(np.quantile(v, 0.9)),
                                   "unc_ratio": float(v.mean() / var_src_med)})
            um = np.array(unc_mean_batches)
            seg_rows.append({
                "scenario": sc, "seed": seed, "n_batches": len(bidx),
                "unc_mean_stream": float(um.mean()),
                "unc_p90_stream": float(np.quantile(unc_p90_batches, 0.9)),
                "unc_ratio_stream": float((um / var_src_med).mean()),
                "unc_slope": float(np.polyfit(np.arange(len(um)), um, 1)[0]) if len(um) > 1 else 0.0,
                "var_src_med": var_src_med,
            })
            print(f"{sc} seed{seed}: unc_ratio={float((um / var_src_med).mean()):.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(seg_rows).to_csv(OUT / "step18_uncertainty_audit_segments.csv", index=False)
    pd.DataFrame(batch_rows).to_csv(OUT / "step18_uncertainty_audit_batches.csv", index=False)
    print("runtime=%.2f min" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
