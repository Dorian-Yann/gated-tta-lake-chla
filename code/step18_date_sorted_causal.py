# step18_date_sorted_causal.py — R2-M2 联合实验：date_sorted 流 × 因果（在线）审计
# 驱动 step18_variants.run_variant：variant="date_sorted"（流按采样日期排序）
# + causal=True（第 b 批的信任判决只用 ≤ b 的批），两组件在该函数内正交。
import sys, time, pathlib

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from step18_variants import run_variant  # noqa: E402

OUT = pathlib.Path("results")
t0 = time.time()
rdf, bdf = run_variant("date_sorted",
                       [{"name": "causal", "executor": "adabn", "causal": True}])
rdf.to_csv(OUT / "step18_date_sorted_causal_runs.csv", index=False)
bdf.to_csv(OUT / "step18_date_sorted_causal_batches.csv", index=False)
print("runs:", len(rdf), "batches:", len(bdf))
print("runtime=%.2f min" % ((time.time() - t0) / 60))
