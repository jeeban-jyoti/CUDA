import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from sklearn.ensemble import ExtraTreesRegressor
D="/mnt/user-data/uploads/BTP Cuda/Correlation Analysis/out/"
R=pd.read_csv(D+"pairs_used_real.csv"); V=pd.read_csv(D+"pairs_used_vapp.csv")
V["preset"]=V.config.str.split().str[1]
mets=[c for c in R.columns if c.startswith("base__") and c in V.columns]
MAP={"mm":["btp_mm_global","btp_mm_smem","polybench_gemm","parboil_sgemm"],"histogram":["btp_histogram","parboil_histo"],
"atm":["btp_atm"],"fft":["btp_fft","shoc_fft"],"pathfinder":["btp_pathfinder"],"hotspot":["rodinia_hotspot"],"srad":["rodinia_srad"],
"kmeans":["rodinia_kmeans"],"bfs":["rodinia_bfs"],"lu_decomp":["rodinia_lud"],"needleman_wunsch":["rodinia_nw"],
"jacobi2d":["polybench_jacobi2d","shoc_stencil2d"],"jacobi3d":["polybench_heat3d","parboil_stencil"],"conv2d":["polybench_conv2d"],
"spmv":["shoc_spmv","parboil_spmv"],"prefix_sum":["shoc_scan","cub_scan"],"lbm_d2q9":["parboil_lbm"],"transpose":["transpose_naive"],
"stats_reduce":["shoc_reduction"],"dot_product":["shoc_reduction"],"nbody":["shoc_md"]}
def X(df):
    x=df[mets].apply(lambda s: np.sign(s)*np.log10(1+s.abs())); x["lc"]=np.log2(df.cluster_size); return x
XR,XV=X(R),X(V); med=pd.concat([XR,XV]).median(); XR,XV=XR.fillna(med),XV.fillna(med)
def fit_pred(xtr,ytr,xte):
    m=ExtraTreesRegressor(300,min_samples_leaf=2,n_jobs=-1,random_state=0); m.fit(xtr,ytr); return m.predict(xte)
# fidelity: z-score distance of preset baselines to real app baselines
mu,sd=pd.concat([XR,XV]).mean(),pd.concat([XR,XV]).std().replace(0,1)
cent=((XR-mu)/sd).groupby(R.group).median()
rows=[];preds={k:[] for k in "ABCD"};ys=[]
for app,pres in MAP.items():
    te=(R.group==app).values
    if te.sum()<4: continue
    y=R.log2_speedup.values[te]; mv=V.preset.isin(pres).values
    pA=fit_pred(XV[mv],V.log2_speedup[mv],XR[te])
    pB=fit_pred(XV,V.log2_speedup,XR[te])
    pC=fit_pred(pd.concat([XV[mv],XR[~te]]),np.r_[V.log2_speedup[mv],R.log2_speedup[~te]],XR[te])
    pD=fit_pred(pd.concat([XV,XR[~te]]),np.r_[V.log2_speedup,R.log2_speedup[~te]],XR[te])
    zp=((XV[mv]-mu)/sd).median(); d=((cent-zp)**2).mean(axis=1)**.5
    r={"app":app,"n_real":int(te.sum()),"n_match_vapp":int(mv.sum()),"real_med_speedup":2**np.median(y),
       "matched_vapp_med_speedup":2**V.log2_speedup[mv].median(),"preset_nearest_real":d.idxmin(),"rank_of_target":int(d.rank()[app])}
    for k,p in zip("ABCD",[pA,pB,pC,pD]):
        r[f"MAE_{k}"]=np.abs(p-y).mean(); r[f"rho_{k}"]=pd.Series(p).rank().corr(pd.Series(y).rank()); preds[k].append(p)
    ys.append(y); rows.append(r)
o=pd.DataFrame(rows); pd.set_option("display.width",260)
print(o.to_string(index=False,float_format=lambda v:f"{v:.2f}"))
y=np.concatenate(ys)
for k,name in zip("ABCD",["matched presets only","all vapps","matched presets + other real apps","all vapps + other real apps"]):
    p=np.concatenate(preds[k]); print(f"{k} {name:38s} pooled rho {pd.Series(p).rank().corr(pd.Series(y).rank()):.2f}  R2 {1-((y-p)**2).sum()/((y-y.mean())**2).sum():.2f}  MAE {np.abs(y-p).mean():.2f}  median per-app MAE {o[f'MAE_{k}'].median():.2f}")
print("apps where preset's nearest real app is itself:",(o.rank_of_target==1).sum(),"of",len(o))
o.to_csv("/mnt/project-files/correlation_analysis/out/matched_vapp_test.csv",index=False)
