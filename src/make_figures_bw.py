"""Black-and-white, print-friendly figures used in the revised paper (hatch patterns instead of colour).
Run:  python src/make_figures_bw.py"""
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import RESULTS
R=str(RESULTS)+"/"; F=str(RESULTS/"figures")+"/"
plt.rcParams["pdf.fonttype"]=42
plt.rcParams.update({"font.family":"serif","font.size":8,"axes.spines.top":False,"axes.spines.right":False,
  "legend.frameon":False,"savefig.bbox":"tight","hatch.linewidth":0.6,"axes.edgecolor":"#222","xtick.color":"#222","ytick.color":"#222"})
s1=json.load(open(R+"stage1_results.json")); s2=json.load(open(R+"stage2_results.json")); cc=json.load(open(R+"cross_corpus_results.json"))
r=dict(s1["results_test"]); r["CL-k-means"]=s2["clkmeans_alone_test"]; r["Hybrid"]=s2["hybrid_test"]
order=["Naive Bayes","Decision Tree","KNN","Logistic Regression","Stacking Ensemble","CL-k-means","Hybrid"]
short={"Naive Bayes":"NB","Decision Tree":"DT","KNN":"KNN","Logistic Regression":"LR","Stacking Ensemble":"Stacking","CL-k-means":"CL-k-means","Hybrid":"Hybrid"}
# styles readable in black-and-white print: fill shade + hatch
ST=[dict(facecolor="#222222",hatch=""),dict(facecolor="white",hatch="////"),dict(facecolor="#bbbbbb",hatch=""),dict(facecolor="white",hatch="....")]
# Fig 3: grouped bars
fig,ax=plt.subplots(figsize=(7.0,2.5))
mets=[("accuracy","Accuracy"),("precision","Precision"),("recall","Recall"),("f1","F1-score")]
x=np.arange(len(order)); w=0.2
for i,(m,lab) in enumerate(mets):
    v=[r[n][m] for n in order]
    ax.bar(x+(i-1.5)*w,v,w,label=lab,edgecolor="black",linewidth=0.6,**ST[i])
ax.set_xticks(x,[short[n] for n in order]); ax.set_ylim(0.70,1.005); ax.set_ylabel("Score on test split")
ax.yaxis.grid(True,color="#dddddd",lw=0.5); ax.set_axisbelow(True)
ax.legend(ncol=4,loc="lower center",bbox_to_anchor=(0.5,1.0))
fig.savefig(F+"fig_metrics.pdf"); fig.savefig(F+"fig_metrics.png",dpi=200); plt.close(fig)
# Fig 5: cross corpus
models=["Naive Bayes","Decision Tree","KNN","Logistic Regression","Stacking Ensemble","CL-k-means alone","Hybrid (Stacking + CL-k-means)"]
lab=["NB","DT","KNN","LR","Stacking","CL-k-means","Hybrid"]
fig,ax=plt.subplots(figsize=(3.5,2.3)); x=np.arange(len(models)); w=0.38
for i,(d,st) in enumerate(zip(list(cc),[ST[0],ST[1]])):
    v=[cc[d][m]["f1"] for m in models]
    b=ax.bar(x+(i-0.5)*w,v,w,label=d.replace("->","→"),edgecolor="black",linewidth=0.6,**st)
    for xx,vv in zip(x+(i-0.5)*w,v): ax.text(xx,vv+0.015,f"{vv:.2f}",ha="center",fontsize=5.5,rotation=90,va="bottom")
ax.set_xticks(x,lab,rotation=30,ha="right"); ax.set_ylim(0,1.12); ax.set_ylabel("F1 on unseen corpus")
ax.legend(ncol=2,loc="lower center",bbox_to_anchor=(0.5,1.0))
fig.savefig(F+"fig_cross_corpus.pdf"); fig.savefig(F+"fig_cross_corpus.png",dpi=200); plt.close(fig)
# Fig 6: time
base=list(s1["results_test"]); fig,axes=plt.subplots(1,2,figsize=(3.5,1.9),sharey=True)
for ax,key,t,st in [(axes[0],"train_time_s","Training time (s)",ST[0]),(axes[1],"test_time_s","Testing time (s)",ST[1])]:
    v=[s1["results_test"][n][key] for n in base]; yy=np.arange(len(base))[::-1]
    ax.barh(yy,v,0.6,edgecolor="black",linewidth=0.6,**st)
    for a,b in zip(v,yy): ax.text(a,b,f" {a:.3g}",va="center",fontsize=6.5)
    ax.set_yticks(yy,[short.get(n,n) for n in base]); ax.set_title(t,fontsize=8); ax.set_xlim(0,max(v)*1.4)
fig.tight_layout(); fig.savefig(F+"fig_time.pdf"); fig.savefig(F+"fig_time.png",dpi=200); plt.close(fig)
# Fig 2: IG terms
terms=s1["top_ig_terms"][:15]; fig,ax=plt.subplots(figsize=(3.5,2.4)); yy=np.arange(len(terms))[::-1]
ax.barh(yy,[s for _,s in terms],0.6,color="#555555"); ax.set_yticks(yy,[t for t,_ in terms]); ax.set_xlabel("Information gain (bits)")
fig.savefig(F+"fig_ig_terms.pdf"); fig.savefig(F+"fig_ig_terms.png",dpi=200); plt.close(fig)
# Fig 4: confusion matrices in grey
fig,axes=plt.subplots(1,2,figsize=(3.5,1.75))
for ax,k,t in [(axes[0],"Stacking Ensemble","Stage 1: Stacking"),(axes[1],"Hybrid","Hybrid (Stage 1 + 2)")]:
    d=r[k]; cm=np.array([[d["tn"],d["fp"]],[d["fn"],d["tp"]]])
    ax.imshow(cm,cmap="Greys",vmin=0,vmax=cm.max()*2.6)
    for (i,j),v in np.ndenumerate(cm): ax.text(j,i,f"{v}",ha="center",va="center",fontsize=8,color="black")
    ax.set_xticks([0,1],["Legit","Phish"]); ax.set_yticks([0,1],["Legit","Phish"]); ax.set_title(t,fontsize=8); ax.set_xlabel("Predicted",fontsize=7)
    for sp in ax.spines.values(): sp.set_visible(False)
axes[0].set_ylabel("Actual",fontsize=7); fig.tight_layout(); fig.savefig(F+"fig_confusion.pdf"); fig.savefig(F+"fig_confusion.png",dpi=200); plt.close(fig)
print("ok")
