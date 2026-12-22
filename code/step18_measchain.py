# -*- coding: utf-8 -*-
"""
步骤 18m（第三轮审稿 R2 测量链，2026-12-21）：纯数据分析，不训练模型
======================================================================
  M1 R2-M1  各场景源/目标池的卫星构成；按传感器分层的负反射率与 n_valid
  M2 R2-M2  n_valid 分布与最小有效像元规则缺失；Landsat 侧 NDWI 分布
  M3 R3-M2  源-目标站点重叠（站点数与目标样本占比）
  M4 R2-m3  亮目标逃逸窗口（任一波段 > 0.2）
  M5 R2-m4  Sentinel-2 反射率下限（1e-4）行数及其对比值特征退化
  M6 R2-m5  B08 与 B8A 互换的直接检验（相关、均值差、方向）
  M7 R2-m6  配对键与景间间隔（day_gap 分布）
  M8 R2-M5  主导机构与州的共线性；机构中位标签差 vs δ_harm 扫描上限
  M9 R2-M5  主协议 δ_harm 扫描扩展到 0.10/0.15/0.20
输出：results/step18_meas_*.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
DATA = ROOT / "data" / "data"
T0 = pd.Timestamp("2023-01-01")
BATCH = 64
pd.set_option("display.width", 200)

l1 = pd.read_csv(DATA / "matchups_all.csv", parse_dates=["date"])
s2df = pd.read_csv(DATA / "s2_matchups.csv", parse_dates=["date"])
l1["sat"] = l1["scene_id"].str[:4]
paired = l1.merge(s2df, on=["site_id", "date"], how="inner", suffixes=("_l1", "_s2"))
paired["sat"] = paired["scene_id"].str[:4]

df = l1.dropna(subset=["chla", "refl_blue", "refl_green", "refl_red", "refl_nir08"]).copy()
state = df["state"].astype(str).to_numpy()
site_all = df["site_id"].astype(str).to_numpy()
date_all = df["date"]
site_pair = paired["site_id"].astype(str).to_numpy()
date_pair = paired["date"]
pre_p = (date_pair <= T0).to_numpy(); post_p = (date_pair > T0).to_numpy()
pre_a = (date_all <= T0).to_numpy(); post_a = (date_all > T0).to_numpy()
m_mnwi = np.isin(state, ["MN", "WI"])

# ============================== M1 卫星构成 ==============================
print("=" * 78)
print("M1  卫星构成与按传感器分层的负反射率")
print("=" * 78)
pools = {
    "L8->S2 源(Landsat ≤t0)": paired[pre_p],
    "L8->S2 目标(S2 >t0)": paired[post_p],
    "S2->L8 源(S2 ≤t0)": paired[pre_p],
    "S2->L8 目标(Landsat >t0)": paired[post_p],
    "MN+WI->FL 源(MN+WI ≤t0)": df[m_mnwi & pre_a],
    "MN+WI->FL 目标(FL >t0)": df[(state == "FL") & post_a],
    "FL->MN+WI 源(FL ≤t0)": df[(state == "FL") & pre_a],
    "FL->MN+WI 目标(MN+WI >t0)": df[m_mnwi & post_a],
}
rows = []
for name, d in pools.items():
    vc = d["sat"].value_counts()
    tot = len(d)
    rows.append({"pool": name, "n": tot,
                 **{f"n_{k}": int(vc.get(k, 0)) for k in ["LC08", "LC09", "LE07"]},
                 **{f"pct_{k}": float(vc.get(k, 0)) / tot for k in ["LC08", "LC09", "LE07"]}})
comp = pd.DataFrame(rows)
print(comp.to_string(index=False))
comp.to_csv(RES / "step18_meas_sensor_composition.csv", index=False)

print("\n全档案按传感器的负反射率与 n_valid：")
neg_rows = []
for sat, d in l1.groupby("sat"):
    r = {"sat": sat, "n": len(d)}
    for b in ["blue", "green", "red", "nir08"]:
        r[f"neg_{b}"] = float((d[f"refl_{b}"] < 0).mean())
    r["neg_any"] = float((d[["refl_blue", "refl_green", "refl_red", "refl_nir08"]] < 0)
                         .any(axis=1).mean())
    r["n_valid_min"] = int(d["n_valid"].min())
    r["n_valid_max"] = int(d["n_valid"].max())
    r["pct_nvalid_lt10"] = float((d["n_valid"] < 10).mean())
    r["pct_nvalid_lt13"] = float((d["n_valid"] < 13).mean())
    r["pct_nvalid_lt20"] = float((d["n_valid"] < 20).mean())
    r["ndwi_p10"] = float(d["ndwi"].quantile(0.10))
    r["ndwi_p50"] = float(d["ndwi"].quantile(0.50))
    r["pct_ndwi_lt0"] = float((d["ndwi"] < 0).mean())
    neg_rows.append(r)
neg = pd.DataFrame(neg_rows)
print(neg.round(4).to_string(index=False))
neg.to_csv(RES / "step18_meas_sensor_qc.csv", index=False)
print(f"\n配对集（2219）卫星构成：{paired['sat'].value_counts().to_dict()}")

# ============================== M2 n_valid ==============================
print("\n" + "=" * 78)
print("M2  n_valid 分布（Landsat 侧）与 NDWI")
print("=" * 78)
print(f"n_valid 取值范围 {l1['n_valid'].min()}–{l1['n_valid'].max()}；"
      f"=25 的行 {int((l1['n_valid']==25).sum())}；"
      f"=3 的行 {int((l1['n_valid']==3).sum())}；=4 的行 {int((l1['n_valid']==4).sum())}")
print(f"n_valid<13 的行 {int((l1['n_valid']<13).sum())} "
      f"({(l1['n_valid']<13).mean():.1%})；<20 的行 {int((l1['n_valid']<20).sum())} "
      f"({(l1['n_valid']<20).mean():.1%})")
print(f"Landsat 侧 ndwi<0（陆地主导窗口）比例 = {(l1['ndwi']<0).mean():.2%}；"
      f"S2 侧 water_frac 最小值 = {s2df['water_frac'].min():.4f}")

# ============================== M3 站点重叠 ==============================
print("\n" + "=" * 78)
print("M3  源-目标站点重叠")
print("=" * 78)
ov_rows = []
for name, (s_src, s_tgt) in {
    "L8->S2": (site_pair[pre_p], site_pair[post_p]),
    "S2->L8": (site_pair[pre_p], site_pair[post_p]),
    "MN+WI->FL": (site_all[m_mnwi & pre_a], site_all[(state == "FL") & post_a]),
    "FL->MN+WI": (site_all[(state == "FL") & pre_a], site_all[m_mnwi & post_a]),
}.items():
    src_set, tgt_set = set(np.unique(s_src)), set(np.unique(s_tgt))
    inter = src_set & tgt_set
    n_tgt_from_inter = int(np.isin(s_tgt, list(inter)).sum())
    ov_rows.append({"scenario": name, "n_src_sites": len(src_set),
                    "n_tgt_sites": len(tgt_set), "n_overlap_sites": len(inter),
                    "n_tgt_samples": len(s_tgt),
                    "n_tgt_from_overlap": n_tgt_from_inter,
                    "pct_tgt_from_overlap": n_tgt_from_inter / len(s_tgt)})
    print(f"{name:<12} 源站点={len(src_set)} 目标站点={len(tgt_set)} "
          f"交集={len(inter)} 目标样本来自交集={n_tgt_from_inter}/{len(s_tgt)} "
          f"({n_tgt_from_inter/len(s_tgt):.1%})")
pd.DataFrame(ov_rows).to_csv(RES / "step18_meas_site_overlap.csv", index=False)

# ============================== M4 亮目标窗口 ==============================
print("\n" + "=" * 78)
print("M4  亮目标逃逸窗口（任一波段 > 0.2）")
print("=" * 78)
br = l1[["refl_blue", "refl_green", "refl_red", "refl_nir08"]].max(axis=1) > 0.2
print(f"行数 = {int(br.sum())}（{br.mean():.2%}）；最大反射率 = "
      f"{l1.loc[br, ['refl_blue','refl_green','refl_red','refl_nir08']].max().max():.4f}")
print(f"按传感器：{l1.loc[br, 'sat'].value_counts().to_dict()}")
print(f"按州：{l1.loc[br, 'state'].value_counts().to_dict()}")
print(f"按景（前 5）：{l1.loc[br, 'scene_id'].value_counts().head(5).to_dict()}")
print(f"全档案 Tier 2 场景行数 = {int(l1['scene_id'].str.endswith('T2').sum())}")
l1.loc[br].to_csv(RES / "step18_meas_bright_windows.csv", index=False)

# ============================== M5 S2 下限 ==============================
print("\n" + "=" * 78)
print("M5  Sentinel-2 反射率下限（1e-4）")
print("=" * 78)
fl_rows = []
for b in ["s2_B02", "s2_B03", "s2_B04", "s2_B08", "s2_B8A"]:
    m = s2df[b] <= 1.0001e-4
    fl_rows.append({"band": b, "n_at_floor": int(m.sum()), "pct": float(m.mean()),
                    "min": float(s2df[b].min())})
print(pd.DataFrame(fl_rows).to_string(index=False))
nir_floor = s2df["s2_B08"] <= 1.0001e-4
red_ok = s2df["s2_B04"] > 1e-3
both = nir_floor & red_ok
ndci = (s2df["s2_B08"] - s2df["s2_B04"]) / (s2df["s2_B08"] + s2df["s2_B04"])
print(f"\n近红外落在下限且红波段正常（>1e-3）的行 = {int(both.sum())}；"
      f"其 NDCI 中位 = {ndci[both].median():.4f}（正常行中位 {ndci[~both].median():.4f}）；"
      f"NIR/R 中位 = {(s2df['s2_B08'][both]/s2df['s2_B04'][both]).median():.4f}")
pd.DataFrame(fl_rows).to_csv(RES / "step18_meas_s2_floor.csv", index=False)

# ============================== M6 B08 vs B8A ==============================
print("\n" + "=" * 78)
print("M6  B08 与 B8A 互换检验")
print("=" * 78)
r = np.corrcoef(s2df["s2_B08"], s2df["s2_B8A"])[0, 1]
d = s2df["s2_B8A"] - s2df["s2_B08"]
print(f"n={len(s2df)}  r(B08,B8A)={r:.4f}  mean(B8A-B08)={d.mean():.3e}  "
      f"median={d.median():.3e}  B8A 更低的比例={float((d<0).mean()):.3%}")
print(f"B08 中位={s2df['s2_B08'].median():.5f}  B8A 中位={s2df['s2_B8A'].median():.5f}")

# ============================== M7 配对键与间隔 ==============================
print("\n" + "=" * 78)
print("M7  配对键与景间间隔")
print("=" * 78)
print(f"配对键 = (site_id, date)，date 为采样日期；Landsat 侧 day_gap 取值 "
      f"{sorted(paired['day_gap_l1'].unique().tolist())}，S2 侧 "
      f"{sorted(paired['day_gap_s2'].unique().tolist())}")
print(f"同景日（两侧 day_gap=0）比例 = "
      f"{float(((paired['day_gap_l1']==0)&(paired['day_gap_s2']==0)).mean()):.1%}；"
      f"Landsat 侧 day_gap=1 的行 {int((paired['day_gap_l1']==1).sum())}，"
      f"S2 侧 {int((paired['day_gap_s2']==1).sum())}")
print(f"采样日期与 S2 景日期最大相差 {int(paired['day_gap_s2'].max())} 天")

# ============================== M8 机构-州共线 ==============================
print("\n" + "=" * 78)
print("M8  主导机构与州的共线性；机构中位标签差")
print("=" * 78)
for tag, d in [("Landsat", l1), ("S2", s2df)]:
    ag = d["site_id"].astype(str).str.split("-").str[0]
    top = ag.value_counts().head(3)
    print(f"\n{tag} 前三机构：")
    for a_, n_ in top.items():
        sub = d[ag == a_]
        st_share = sub["state"].value_counts(normalize=True)
        print(f"  {a_:<16} n={n_:<5} 占比={n_/len(d):.2%} "
              f"中位 chl-a={sub['chla'].median():.2f} "
              f"最大州占比={st_share.iloc[0]:.1%}（{st_share.index[0]}）")
# 机构中位标签差（log10）
ag_all = df["site_id"].astype(str).str.split("-").str[0]
med = df.groupby(ag_all)["chla"].median()
cnt = df.groupby(ag_all)["chla"].size()
big = med[cnt >= 30]
print(f"\n样本数≥30 的机构中位 chl-a 跨度：{big.min():.2f}–{big.max():.2f} µg/L "
      f"= {np.log10(big.max())-np.log10(big.min()):.3f} log10")
top3 = ag_all.value_counts().head(3).index.tolist()
print(f"前三机构中位差（log10）："
      f"{[round(float(np.log10(med[a])),3) for a in top3]}，"
      f"两两最大差 = "
      f"{max(abs(np.log10(med[top3[0]])-np.log10(med[top3[1]])), abs(np.log10(med[top3[0]])-np.log10(med[top3[2]])), abs(np.log10(med[top3[1]])-np.log10(med[top3[2]]))):.3f}")

# ============================== M9 δ_harm 扩展 ==============================
print("\n" + "=" * 78)
print("M9  主协议 δ_harm 扫描扩展（step4 批表）")
print("=" * 78)
bat = pd.read_csv(RES / "step4_gate_batches.csv")
clean = bat[~bat["corrupt"]]
rows = []
for dlt in [0.0, 0.01, 0.02, 0.03, 0.05, 0.10, 0.15, 0.20]:
    hu = float(((clean["rmse_uncond"] - clean["rmse_frozen"]) > dlt).mean())
    cov = clean[clean["rmse_gated"].notna()]
    hg = float(((cov["rmse_gated"] - cov["rmse_frozen"]) > dlt).mean())
    n_seg_harm = int((clean.groupby(["scenario", "seed"])
                      .apply(lambda g: ((g["rmse_uncond"] - g["rmse_frozen"]) > dlt).any(),
                             include_groups=False)).sum())
    rows.append({"delta_harm": dlt, "harm_rate_uncond": hu, "harm_rate_gated": hg,
                 "n_harmful_segments": n_seg_harm})
    print(f"  δ={dlt:.2f}  uncond 害批率={hu:.4f}  gated={hg:.4f}  有害段数={n_seg_harm}/20")
pd.DataFrame(rows).to_csv(RES / "step18_meas_delta_sweep.csv", index=False)
print("\nsaved: step18_meas_sensor_composition.csv / _sensor_qc.csv / _site_overlap.csv / "
      "_bright_windows.csv / _s2_floor.csv / _delta_sweep.csv")
