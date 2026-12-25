import sys, pathlib, json, numpy as np,pandas as pd
from scipy.special import xlogy
from sklearn.metrics import average_precision_score,roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
repo=pathlib.Path(__file__).resolve().parent / 'SBERClientAnomalies-main';sys.path.insert(0,str(repo))
from common import *
nb=json.load(open(repo/'notebooks/30_methods_benchmark_synthetic.ipynb'))
exec(''.join(nb['cells'][3]['source']))

def persistence_score(panel, window=8):
    out=np.zeros(len(panel))
    for _,g in panel.groupby('client',sort=False):
        x=g.dominant_group.to_numpy(); z=(x[1:]==x[:-1]).astype(float); cs=np.r_[0,np.cumsum(z)]
        for t in range(window+12,len(x)):
            nr=window; no=t-window; sr=cs[t]-cs[t-window]; so=cs[t-window]; pr=sr/nr; po=so/no
            if pr>=po: continue
            p=(sr+so)/(nr+no)
            def ll(k,n,p): return xlogy(k,p)+xlogy(n-k,1-p)
            out[g.index[t]]=2*(ll(sr,nr,pr)+ll(so,no,po)-ll(sr+so,nr+no,p))
    return out

def matrix_score(panel,window=8):
    out=np.zeros(len(panel)); cats=sorted(panel.dominant_group.unique()); k=len(cats); idx={x:i for i,x in enumerate(cats)}
    for _,g in panel.groupby('client',sort=False):
        x=g.dominant_group.map(idx).to_numpy(); trans=x[:-1]*k+x[1:]
        for t in range(window+12,len(x)):
            old=np.bincount(trans[:t-window],minlength=k*k).reshape(k,k)
            new=np.bincount(trans[t-window:t],minlength=k*k).reshape(k,k)
            def ll(c):
                p=np.divide(c,c.sum(axis=1,keepdims=True),out=np.zeros_like(c,dtype=float),where=c.sum(axis=1,keepdims=True)>0)
                return xlogy(c,p).sum()
            out[g.index[t]]=2*(ll(old)+ll(new)-ll(old+new))
    return out

allres=[]
for seed in [42,43,44,45,46]:
    df,cps=generate_scenario('S3',seed=seed); y=df.is_true_anomaly.to_numpy(); scores=run_detectors(df) if seed==42 else {'markov':markov_score(df),'js_composition':js_score(df)}
    scores['persistence_drop_glr']=persistence_score(df); scores['transition_glr']=matrix_score(df)
    row={'seed':seed,'base':y.mean(),**{k:average_precision_score(y,s) for k,s in scores.items()}};allres.append(row); print(row,flush=True)
    if seed==42:
      # Fixed before and after windows; new labels only for retrospective regime discrimination.
      cats=sorted(df.dominant_group.unique()); k=len(cats); idx={x:i for i,x in enumerate(cats)}
      for L in [4,8,16]:
        feats=[]; labels=[]; groups=[]
        for cid,g in df.groupby('client'):
          cp=cps[cid][0]; states=g.dominant_group.map(idx).to_numpy()
          for lab,x in [(0,states[cp-L:cp]),(1,states[cp+1:cp+1+L])]:
            h=np.bincount(x,minlength=k)/L; tr=np.bincount(x[:-1]*k+x[1:],minlength=k*k)/(L-1)
            feats.append(np.r_[h,tr,np.mean(x[1:]==x[:-1])]); labels.append(lab);groups.append(cid)
        X=np.array(feats); y2=np.array(labels); gs=np.array(groups)
        metrics={a:[] for a in ('hist','transitions','self_transition')}
        for train,test in GroupShuffleSplit(n_splits=10,test_size=.3,random_state=42).split(X,y2,gs):
          for name,xx in [('hist',X[:,:k]),('transitions',X),('self_transition',-X[:,-1:])]:
            # use logistic model to avoid overfitting in 160 windows; untrained self rate baseline
            if name=='self_transition': p=xx[test,0]
            else: p=LogisticRegression(C=1,max_iter=1000).fit(xx[train],y2[train]).predict_proba(xx[test])[:,1]
            metrics[name].append(roc_auc_score(y2[test],p))
        print('window',L,{n:(round(np.mean(s),3),round(np.std(s),3)) for n,s in metrics.items()},flush=True)
    
pd.DataFrame(allres).to_csv(repo.parent / 'bank_pilot_results.csv',index=False)
