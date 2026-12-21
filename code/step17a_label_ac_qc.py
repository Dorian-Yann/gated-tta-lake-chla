# -*- coding: utf-8 -*-
"""
步骤 17a：标签机构分层 QC 与大气校正残差筛查（论文 §5.1 支撑表）
==================================================================
输出：
  results/step17_label_qc.csv  每传感器 × 机构的样本数、站点数、chl-a 分位
  results/step17_ac_screen.csv 每波段 n / min / max / 负值率 / 零值率 / >0.2 比例
机构 = site_id 的 '-' 前缀（WQP 站点编码惯例），不做样本量过滤。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step2_nn_tta as s2  # noqa: E402


def main():
    l1 = pd.read_csv(s2.DATA / "matchups_all.csv")
    s2df = pd.read_csv(s2.DATA / "s2_matchups.csv")

    # ---------- 标签机构分层 ----------
    # 机构口径与已发布表一致：site_id 取 '-' 前缀并剥离 '_WQX' 后缀；
    # 分位数用 lower 插值（p10/p90/median 保留 2 位，max 保留 1 位）。
    rows = []
    for sensor, df in [("Landsat", l1), ("Sentinel-2", s2df)]:
        d = df.dropna(subset=["chla", "site_id"]).copy()
        d["agency"] = (d["site_id"].astype(str).str.split("-").str[0]
                       .str.replace("_WQX", "", regex=False))
        for ag, g in d.groupby("agency"):
            c = g["chla"].to_numpy(dtype=float)
            rows.append({"sensor": sensor, "agency": ag, "n_samples": len(g),
                         "n_sites": g["site_id"].nunique(),
                         "chla_p10": round(float(np.quantile(c, 0.10, method="lower")), 2),
                         "chla_median": round(float(np.median(c)), 2),
                         "chla_p90": round(float(np.quantile(c, 0.90, method="lower")), 2),
                         "chla_max": round(float(c.max()), 1)})
    qc = pd.DataFrame(rows)
    qc.to_csv(s2.ROOT / "results" / "step17_label_qc.csv", index=False)
    print(f"label_qc: {len(qc)} rows "
          f"(Landsat {sum(qc.sensor=='Landsat')}, S2 {sum(qc.sensor=='Sentinel-2')})")

    # ---------- AC 残差筛查 ----------
    bands = [("Landsat", "refl_blue"), ("Landsat", "refl_green"),
             ("Landsat", "refl_red"), ("Landsat", "refl_nir08"),
             ("Sentinel-2", "s2_B02"), ("Sentinel-2", "s2_B03"),
             ("Sentinel-2", "s2_B04"), ("Sentinel-2", "s2_B08")]
    arows = []
    for sensor, col in bands:
        src = l1 if sensor == "Landsat" else s2df
        v = src[col].dropna().to_numpy(dtype=float)
        arows.append({"sensor": sensor, "band": col, "n": len(v),
                      "min": round(float(v.min()), 5), "max": round(float(v.max()), 4),
                      "pct_neg": round(float((v < 0).mean() * 100), 3),
                      "pct_zero": round(float((v == 0).mean() * 100), 3),
                      "pct_above_0.2": round(float((v > 0.2).mean() * 100), 3)})
    ac = pd.DataFrame(arows)
    ac.to_csv(s2.ROOT / "results" / "step17_ac_screen.csv", index=False)
    print(ac.to_string(index=False))


if __name__ == "__main__":
    main()
