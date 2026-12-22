import pandas as pd, numpy as np, os, glob
R="results"
frames=[]
for f in sorted(glob.glob(os.path.join(R,"step18_var_*_runs.csv"))):
    d=pd.read_csv(f); frames.append(d)
df=pd.concat(frames,ignore_index=True)
df=df[df.variant!="core"]
print("variants:",sorted(df.variant.unique()))
pd.set_option("display.width",250); pd.set_option("display.max_columns",40)

# per-variant summary over segments (scenario x seed)
def summ(g):
    return pd.Series({
      "n_seg":len(g),
      "trusted":int(g.trusted.sum()),
      "harm_un_mean":g.harm_rate_uncond.mean(),
      "harm_gt_mean":g.harm_rate_gated.mean(),
      "gt_harm_seg":int((g.harm_rate_gated>0).sum()),
      "un_harm_seg":int((g.harm_rate_uncond>0).sum()),
      "harm_gt_pooled":np.average(g.harm_rate_gated,weights=g.n_tgt) if g.n_tgt.sum() else np.nan,
      "rmse_fr":g.rmse_frozen.mean(),"rmse_un":g.rmse_uncond.mean(),"rmse_gt":g.rmse_gated.mean(),
      "adapt":g.n_adapt.sum(),"rej":g.n_reject.sum(),"acc":g.n_accept.sum(),"acc_untr":g.n_accept_untrusted.sum(),
      "n_src":g.n_src.mean(),"n_tgt":g.n_tgt.mean(),"sitedrop":g.n_siteblock_drop.mean(),
    })
print("\n=== per variant (all segments) ===")
print(df.groupby("variant").apply(summ,include_groups=False).round(4).to_string())
print("\n=== trusted segments only ===")
print(df[df.trusted].groupby("variant").apply(summ,include_groups=False).round(4).to_string())
print("\n=== gated harmful segments detail ===")
bad=df[df.harm_rate_gated>0][["variant","scenario","seed","coherence","seg_gain_ratio","trusted","rmse_frozen","rmse_uncond","rmse_gated","harm_rate_uncond","harm_rate_gated","n_adapt","n_reject"]]
print(bad.round(4).to_string(index=False))
