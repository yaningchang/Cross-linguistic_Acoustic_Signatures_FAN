# analyse_greek_calibration.py  (focused R1-6 set)
import os, numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score,
                             brier_score_loss, confusion_matrix)
from sklearn.calibration import calibration_curve

BASE='result_presplit_all_examples_preprocessed_hidden256_per_dim'
OUT=os.path.join(BASE,'greek_calibration')
LANGS=['en','zh','combined']
TITLE={'en':'English\u2192Greek (TD)','zh':'Chinese\u2192Greek (STFT)','combined':'Combined\u2192Greek (STFT)'}

def sens_spec(y,pred):
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    sens=tp/(tp+fn) if (tp+fn)>0 else 0.0
    spec=tn/(tn+fp) if (tn+fp)>0 else 0.0
    npv=tn/(tn+fn) if (tn+fn)>0 else float('nan')
    return sens,spec,npv

summary=[]
data={}
for lang in LANGS:
    P=np.load(os.path.join(OUT,f'seed_probs_{lang}.npy'))   # [10,46]
    y=np.load(os.path.join(OUT,f'labels_{lang}.npy')).astype(int)
    data[lang]=(P,y)
    # per-seed metrics (matches paper aggregation) -> mean±SD
    per=[]
    for s in range(P.shape[0]):
        p=P[s]; pred=(p>0.5).astype(int)
        se,sp,npv=sens_spec(y,pred)
        per.append(dict(auc=roc_auc_score(y,p), ap=average_precision_score(y,p),
                        f1=f1_score(y,pred,zero_division=0), sens=se, spec=sp, npv=npv,
                        uar=(se+sp)/2, brier=brier_score_loss(y,p)))
    per=pd.DataFrame(per)
    # seed-mean probability ensemble
    pm=P.mean(axis=0)
    predm=(pm>0.5).astype(int); se05,sp05,npv05=sens_spec(y,predm)
    # threshold sweep on seed-mean probs
    ths=np.unique(np.round(pm,4)); 
    grid=np.linspace(0.01,0.99,197)
    f1s=[f1_score(y,(pm>t).astype(int),zero_division=0) for t in grid]
    uars=[]; 
    for t in grid:
        se,sp,_=sens_spec(y,(pm>t).astype(int)); uars.append((se+sp)/2)
    f1s=np.array(f1s); uars=np.array(uars)
    t_f1=grid[int(np.argmax(f1s))]; f1_best=f1s.max()
    t_j=grid[int(np.argmax(uars))]; uar_best=uars.max()
    se_opt,sp_opt,_=sens_spec(y,(pm>t_f1).astype(int))
    row=dict(lang=lang,
             auc_mean=per.auc.mean(),auc_sd=per.auc.std(),
             ap_mean=per.ap.mean(),ap_sd=per.ap.std(),
             f1_mean=per.f1.mean(),f1_sd=per.f1.std(),
             sens_mean=per.sens.mean(),spec_mean=per.spec.mean(),
             uar_mean=per.uar.mean(),uar_sd=per.uar.std(),
             brier_mean=per.brier.mean(),brier_sd=per.brier.std(),
             ens_auc=roc_auc_score(y,pm),ens_ap=average_precision_score(y,pm),
             ens_brier=brier_score_loss(y,pm),
             npv_mean=per.npv.mean(),npv_sd=per.npv.std(),
             f1_at_0p5=f1_score(y,predm,zero_division=0),sens_0p5=se05,spec_0p5=sp05,npv_0p5=npv05,
             t_f1opt=t_f1,f1_opt=f1_best,sens_opt=se_opt,spec_opt=sp_opt,
             t_youden=t_j,uar_opt=uar_best)
    summary.append(row)
    np.save(os.path.join(OUT,f'sweep_{lang}.npy'),np.vstack([grid,f1s,uars]))

S=pd.DataFrame(summary)
S.to_csv(os.path.join(OUT,'greek_calibration_summary.csv'),index=False)
pd.set_option('display.width',200,'display.max_columns',40)
print(S.round(3).to_string(index=False))

# ---- Figure 1: per-class score distributions (seed-mean prob) ----
fig,axes=plt.subplots(1,3,figsize=(11,3.6),sharey=True)
for ax,lang in zip(axes,LANGS):
    P,y=data[lang]; pm=P.mean(axis=0)
    for cls,col,lab in [(0,'#1f77b4','NC'),(1,'#d62728','Patient (AD/MCI)')]:
        v=pm[y==cls]; x=np.random.RandomState(0).normal(cls,0.06,size=len(v))
        ax.scatter(x,v,s=22,alpha=.7,color=col,edgecolor='k',linewidth=.3,label=lab)
        ax.plot([cls-0.18,cls+0.18],[v.mean()]*2,color=col,lw=2)
    ax.axhline(0.5,ls='--',color='grey',lw=1)
    ax.set_xticks([0,1]); ax.set_xticklabels(['NC','Patient']); ax.set_xlim(-0.5,1.5)
    ax.set_title(TITLE[lang],fontsize=10); ax.set_ylim(0,1)
    if lang=='en': ax.set_ylabel('Predicted P(patient)')
axes[-1].legend(fontsize=8,loc='upper right')
fig.suptitle('Zero-shot Greek: predicted-score distributions by true class',fontsize=11)
fig.tight_layout(rect=[0,0,1,0.96])
fig.savefig(os.path.join(OUT,'greek_score_dist.png'),dpi=300); plt.close(fig)

# ---- Figure 2: threshold sweep (F1 & UAR vs threshold) ----
fig,axes=plt.subplots(1,3,figsize=(11,3.6),sharey=True)
for ax,lang in zip(axes,LANGS):
    g,f1s,uars=np.load(os.path.join(OUT,f'sweep_{lang}.npy'))
    ax.plot(g,f1s,color='#d62728',label='F1')
    ax.plot(g,uars,color='#1f77b4',label='UAR')
    ax.axvline(0.5,ls='--',color='grey',lw=1,label='default 0.5')
    tb=g[int(np.argmax(f1s))]; ax.axvline(tb,ls=':',color='#d62728',lw=1.2)
    ax.set_title(TITLE[lang],fontsize=10); ax.set_xlabel('Decision threshold'); ax.set_ylim(0,1)
    if lang=='en': ax.set_ylabel('Score')
axes[-1].legend(fontsize=8,loc='lower center')
fig.suptitle('Zero-shot Greek: F1 and UAR vs decision threshold',fontsize=11)
fig.tight_layout(rect=[0,0,1,0.96])
fig.savefig(os.path.join(OUT,'greek_threshold_sweep.png'),dpi=300); plt.close(fig)

# ---- Figure 3 (supplementary): reliability curve (caveated, few bins) ----
fig,ax=plt.subplots(figsize=(4.4,4.2))
ax.plot([0,1],[0,1],'--',color='grey',lw=1,label='Perfect')
for lang,col in zip(LANGS,['#2ca02c','#1f77b4','#d62728']):
    P,y=data[lang]; pm=P.mean(axis=0)
    frac,mean_pred=calibration_curve(y,pm,n_bins=4,strategy='quantile')
    ax.plot(mean_pred,frac,'o-',color=col,label=f"{lang} (Brier={brier_score_loss(y,pm):.2f})")
ax.set_xlabel('Mean predicted P(patient)'); ax.set_ylabel('Observed fraction patient')
ax.set_title('Greek reliability (4 quantile bins; n=46)',fontsize=10)
ax.legend(fontsize=8); fig.tight_layout()
fig.savefig(os.path.join(OUT,'greek_reliability.png'),dpi=300); plt.close(fig)
print('\nfigures + summary saved to',OUT)
