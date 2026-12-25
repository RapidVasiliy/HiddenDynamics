import argparse,pathlib,numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
ROOT=pathlib.Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description='Stationary Markov mechanism discrimination')
parser.add_argument('--matrix', type=pathlib.Path, default=ROOT/'SBERClientAnomalies-main/outputs/tables/10_transition_matrix_dominant_group.csv', help='Authorized aggregate row-stochastic matrix CSV with row labels')
parser.add_argument('--synthetic', action='store_true', help='Use a non-proprietary example instead of an empirical matrix')
parser.add_argument('--n', type=int, default=12000, help='Number of trajectories per mechanism (at least 100)')
args=parser.parse_args()
if args.n < 100: parser.error('--n must be >= 100')
if args.synthetic:
    # Deliberately non-reversible toy chain, unrelated to any customer data.
    P=np.array([[.70,.20,.10],[.10,.65,.25],[.20,.10,.70]])
else:
    P=pd.read_csv(args.matrix,index_col=0).to_numpy(float)
if P.ndim!=2 or P.shape[0]!=P.shape[1] or not np.isfinite(P).all() or np.any(P<0) or np.any(P.sum(axis=1)<=0):
    raise ValueError('Expected a finite nonnegative square transition matrix with nonzero rows')
P=np.maximum(P,1e-8);P/=P.sum(1,keepdims=True)
k=len(P); pi=np.ones(k)/k
for i in range(500):pi=pi@P
ind=np.tile(pi,(k,1)); rev=(P.T*pi[None,:])/pi[:,None];rev/=rev.sum(1,keepdims=True)
rng=np.random.default_rng(42);n=args.n

def samp(R,L):
 cdf=np.cumsum(R,axis=1);x=np.empty((n,L),dtype=np.int16);x[:,0]=rng.choice(k,size=n,p=pi)
 for i in range(1,L):x[:,i]=np.minimum((rng.random((n,1))>cdf[x[:,i-1]]).sum(1),k-1)
 return x

rows=[]
for name,Q in [('half_dependence',.5*P+.5*ind),('independent',ind),('time_reversal',rev)]:
 assert np.max(np.abs(pi@Q-pi))<1e-10
 kl=float(np.sum(pi[:,None]*P*np.log(P/Q)))
 X0=samp(P,64); X1=samp(Q,64); X=np.r_[X0,X1]; y=np.r_[np.zeros(n),np.ones(n)]; train,test=train_test_split(np.arange(len(y)),test_size=.5,stratify=y,random_state=42)
 row0=np.arange(len(X)); print('regime',name,'stationary_error',np.max(np.abs(pi@Q-pi)),'selfP',np.dot(pi,np.diag(P)),'selfQ',np.dot(pi,np.diag(Q)),'KL_PQ_nats',kl,flush=True)
 for L in [4,8,16,32,64]:
  x=X[:,:L]; hist=np.array([(x==s).sum(1)/L for s in range(k)]).T
  # histogram-only RF can use distributional variation, not ordering
  model=RandomForestClassifier(n_estimators=100,min_samples_leaf=15,random_state=42,n_jobs=2).fit(hist[train],y[train]); pred=model.predict_proba(hist[test])[:,1]
  # oracle likelihood ratio for simple hypotheses with common pi
  llr=np.log(Q[x[:,:-1],x[:,1:]]/P[x[:,:-1],x[:,1:]]).sum(1)
  row=dict(regime=name,window=L,auc_hist=roc_auc_score(y[test],pred),auc_oracle=roc_auc_score(y[test],llr[test]),kl=kl,n_test=len(test));rows.append(row);print(row,flush=True)
pd.DataFrame(rows).to_csv(ROOT/'bank_equal_marginals_results.csv',index=False)
