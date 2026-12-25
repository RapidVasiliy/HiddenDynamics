import json, pathlib, ast, numpy as np, pandas as pd
from scipy.sparse import csr_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score,balanced_accuracy_score
from sklearn.model_selection import train_test_split
from concurrent.futures import ProcessPoolExecutor
ROOT=pathlib.Path(__file__).resolve().parent; nb=json.load(open(next(ROOT.glob('topology*/city*ipynb'))))
# Reuse original curve preprocessing and feature extraction, but not data-loading cells.
CITY_WINDOW_POINTS=13; N_WEEKLY_POINTS=13; DAYS_PER_WEEK_BIN=7
for c in [4,11]:
    parsed=ast.parse(''.join(nb['cells'][c]['source']))
    funcs=[n for n in parsed.body if isinstance(n,ast.FunctionDef)]
    exec(compile(ast.Module(body=funcs,type_ignores=[]),'<original notebook>','exec'))
N=2000;T=200

def new_graph(kind,seed):
 rng=np.random.default_rng(seed); adj=[set() for _ in range(N)]
 def add(i,j): adj[i].add(j);adj[j].add(i)
 def remove(i,j): adj[i].remove(j);adj[j].remove(i)
 if kind=='BA5':
  m=5
  for j in range(1,m+1):add(0,j)
  repeated=[0]*m+list(range(1,m+1))
  for i in range(m+1,N):
   targets=set()
   while len(targets)<m:targets.add(repeated[int(rng.integers(len(repeated)))])
   for j in sorted(targets):add(i,j);repeated.append(j)
   repeated.extend([i]*m)
 else:
  k=int(kind[2:]);p=.1
  for j in range(1,k//2+1):
   for i in range(N):add(i,(i+j)%N)
  for j in range(1,k//2+1):
   for i in range(N):
    v=(i+j)%N
    if rng.random()<p:
     w=int(rng.integers(N))
     while w==i or w in adj[i]:w=int(rng.integers(N))
     remove(i,v);add(i,w)
 rows=np.repeat(np.arange(N),[len(i) for i in adj]);cols=np.array([j for i in adj for j in sorted(i)])
 return csr_matrix((np.ones(len(rows),dtype=np.int32),(rows,cols)),shape=(N,N))

def sim_graph(job):
 kind,graph_id=job
 A=new_graph(kind,1000+graph_id+100*['BA5','WS8','WS10'].index(kind));rng=np.random.default_rng(90000+graph_id+100*['BA5','WS8','WS10'].index(kind))
 pars=[(lam,tau) for lam in [1,4,12] for tau in [.02,.03,.04,.05] for _ in range(4)]
 lam=np.array([x[0] for x in pars]); tau=np.array([x[1] for x in pars]);B=len(pars)
 state=np.zeros((N,B),dtype=np.int8); incidence=np.zeros((T+1,B),int)
 # Equivalent transition probabilities to SEIR_network_with_poisson; independent graph realizations, vectorized random draws.
 for day in range(T+1):
  Sus=state==0; E=state==1; I=state==2
  counts=A@I.astype(np.int32); new=(rng.random((N,B)) < (1-(1-tau[None,:])**counts)) & Sus
  if day<20:
   for j,n in enumerate(rng.poisson(lam)):
    if n:
     s=np.flatnonzero(Sus[:,j]); n=min(n,len(s))
     if n: new[rng.choice(s,n,replace=False),j]=True
  progress=E&(rng.random((N,B))<.1); recovery=I&(rng.random((N,B))<.08)
  state[new]=1;state[progress]=2;state[recovery]=3
  incidence[day]=new.sum(axis=0)
 rec=[]
 for j,(l,t) in enumerate(pars): rec.append(dict(kind=kind,graph=graph_id,lam=l,tau=t,inc=incidence[:,j],mean_degree=A.nnz/N))
 return rec

def feat_curve(weekly):
 # same 21-feature definition with length adapted to the given window
 global CITY_WINDOW_POINTS
 CITY_WINDOW_POINTS=len(weekly)
 return list(curve_feature_row(normalize_shape(weekly)).values())

def get_frames(raw,typ):
 rows=[]
 for r in raw:
  inc=r['inc']; base={k:v for k,v in r.items() if k!='inc'}
  if typ=='peak13':
   w,_,_=fixed_window_around_peak(inc,49,42)
   if len(w)!=91:continue
   weekly=daily_window_to_weekly_shape(w)
  else:
   L=int(typ[5:]);weekly=inc[:7*L].reshape(L,7).mean(1)
  rows.append(dict(**base,feat=feat_curve(weekly)))
 return pd.DataFrame(rows)

def run(raw):
 result=[]
 for typ in ['peak13','early4','early8','early13']:
  df=get_frames(raw,typ)
  for ws in ['WS8','WS10']:
   d=df[df.kind.isin(['BA5',ws])].reset_index(drop=True);X=np.stack(d.feat);y=(d.kind=='BA5').astype(int).to_numpy(); groups=d.graph.to_numpy()
   # Fixed graph-level holdout, class-specific independent graph instances. Group index equal for classes by design.
   train=np.where(groups<5)[0];test=np.where(groups>=5)[0]
   for mode in ['graph_holdout','random_split']:
    if mode=='random_split': train,test=train_test_split(np.arange(len(y)),test_size=.375,stratify=y,random_state=42)
    model=RandomForestClassifier(n_estimators=200,min_samples_leaf=3,class_weight='balanced_subsample',random_state=42,n_jobs=2).fit(X[train],y[train]); pred=model.predict_proba(X[test])[:,1]
    row=dict(window=typ,ws=ws,split=mode,n_train=len(train),n_test=len(test),n_ba=int(y[test].sum()),auc=roc_auc_score(y[test],pred),ba=balanced_accuracy_score(y[test],pred>=.5));result.append(row);print(row,flush=True)
 pd.DataFrame(result).to_csv(ROOT/'epi_pilot_results.csv',index=False)
if __name__=='__main__':
 jobs=[(kind,i) for kind in ['BA5','WS8','WS10'] for i in range(8)]
 raw=[]
 with ProcessPoolExecutor(max_workers=5) as p:
  for i,rs in enumerate(p.map(sim_graph,jobs)):raw+=rs;print('simulated',i+1,len(jobs),rs[0]['kind'],rs[0]['mean_degree'],flush=True)
 run(raw)
