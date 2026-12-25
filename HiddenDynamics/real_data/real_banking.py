"""Local-only bank trajectory experiments; never export records, identifiers or fitted matrices."""
from __future__ import annotations
import json, os, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import rel_entr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

ROOT=Path(__file__).resolve().parent
RUN=Path(os.environ.get('HD_RUN_DIR', ROOT/'private'/'real_bank_run')).expanduser().resolve()
RUN.mkdir(parents=True,exist_ok=True)
OUT=RUN/'aggregate'; OUT.mkdir(exist_ok=True)
SEED=42
GROUPS=('beauty','charity','dwelling','food','fun','health','kids','misc','nonfood','outfit','remote','telecom','travel','other')
VALUES=('survival','socialization','self_realization','other')
TRAIN_END=pd.Timestamp('2019-12-29'); VAL_END=pd.Timestamp('2020-03-01')
STATE_COLS={'group':('state_group', GROUPS), 'value':('state_value', VALUES)}
MIN_REPORT_CLIENTS=int(os.environ.get('HD_MIN_REPORT_CLIENTS', '50'))
FAST=os.environ.get('HD_FAST','0')=='1'
RUN_SETTINGS={'protocol_version': '1.0', 'fast': FAST, 'min_report_clients': MIN_REPORT_CLIENTS}

def save(name, table):
    p=OUT/f'{name}.csv'; pd.DataFrame(table).to_csv(p,index=False,encoding='utf-8-sig'); print('Saved',p.name,len(table)); return pd.DataFrame(table)

def clean(x):
    s=x.astype('string').str.strip().str.lower(); return s.mask(s.isna()|s.eq('')|s.str.fullmatch(r'\d+'))

def prepare(path, sample=1., chunksize=500_000, exclude_money=True, trim_edges=True, sep=',', encoding='utf-8-sig'):
    """Chunked exact additive group/value sums; unobserved weeks remain missing.
    ID hashes are for stable local indexing only, NOT anonymously shareable.
    No selection on future activity; fixed vocabulary, and unknown valid categories kept as other.
    """
    if (RUN/'panel_private.parquet').exists() or any(OUT.iterdir()):
        raise FileExistsError('Run directory already contains results. Use a new HD_RUN_DIR or archive the previous run before preparing again: '+str(RUN))
    path=Path(path).expanduser().resolve(); assert path.is_file(), f'File not found: {path}'
    if not 0<sample<=1: raise ValueError('sample must be in (0,1]')
    cols=['client','date','amt','group','value']; header=pd.read_csv(path,nrows=0,sep=sep,encoding=encoding)
    missing=set(cols)-set(header.columns)
    if missing: raise ValueError(f'Missing expected columns: {sorted(missing)}; see README / source schema.')
    store=RUN/'_partial';store.mkdir(exist_ok=True)
    # Use a unique subdirectory to avoid mixing old runs.
    import tempfile
    with tempfile.TemporaryDirectory(prefix='agg_',dir=store) as tmp:
        tmp=Path(tmp); totals={'raw_rows':0,'valid_before_sample':0,'used_rows':0,'bad_date_or_amount_or_id':0,'invalid_category':0,'money_excluded':0,'group_other_rows':0,'value_other_rows':0}
        pths={'group':[],'value':[]}; first=None; last=None
        for i,c in enumerate(pd.read_csv(path,usecols=cols,dtype={'client':'string','group':'string','value':'string'},chunksize=chunksize,sep=sep,encoding=encoding)):
            totals['raw_rows']+=len(c); c['date']=pd.to_datetime(c.date,errors='coerce'); c['amt']=pd.to_numeric(c.amt,errors='coerce')
            good=c.date.notna()&c.amt.gt(0)&np.isfinite(c.amt)&c.client.notna()&c.client.str.strip().ne('')
            totals['bad_date_or_amount_or_id']+=int((~good).sum());c=c.loc[good].copy()
            if not len(c):continue
            lo,hi=c.date.min(),c.date.max();first=lo if first is None else min(first,lo);last=hi if last is None else max(last,hi)
            c['group']=clean(c.group); c['value']=clean(c.value)
            invalid=c.group.isna()|c.value.isna()|c.group.isin(['unknown_group','unknown'])|c.value.isin(['unknown_value','unknown'])
            totals['invalid_category']+=int(invalid.sum());c=c.loc[~invalid].copy()
            if exclude_money:
                m=c.value.eq('money');totals['money_excluded']+=int(m.sum());c=c.loc[~m].copy()
            totals['valid_before_sample']+=len(c)
            cid=pd.util.hash_pandas_object(c.client.astype('string'),index=False).to_numpy(np.uint64)
            keep=(cid%np.uint64(1_000_000))<int(sample*1_000_000)
            c=c.loc[keep].copy();c['cid']=cid[keep]; totals['used_rows']+=len(c)
            if not len(c):continue
            c['date']=c.date.dt.to_period('W-SUN').dt.end_time.dt.normalize()
            c['value']=c.value.replace({'self-development':'self_realization','self_development':'self_realization','selfdevelopment':'self_realization','self-realization':'self_realization'})
            for kind,vocab in [('group',GROUPS),('value',VALUES)]:
                c[kind]=c[kind].where(c[kind].isin(vocab),'other');totals[f'{kind}_other_rows']+=int(c[kind].eq('other').sum())
                g=c.groupby(['cid','date',kind],observed=True).amt.agg(['sum','size']).reset_index();g[kind]=g[kind].astype('category');g['sum']=g['sum'].astype('float64');g['size']=g['size'].astype('int64')
                # Hash partitions avoid concatenating the entire raw transaction table.
                g['part']=(g.cid%np.uint64(32)).astype('int16')
                for part,sub in g.groupby('part',sort=False):
                    p=tmp/f'{kind}_{int(part)}_{i}.parquet';sub.drop(columns='part').to_parquet(p,index=False);pths[kind].append(p)
            if (i+1)%10==0: print('chunks processed',i+1,'transactions kept',totals['used_rows'])
        if not totals['used_rows']:raise ValueError('No valid transactions. Check category mappings and sample.')
        panels=[]
        for part in range(32):
            tables=[]
            for kind,vocab in [('group',GROUPS),('value',VALUES)]:
                pp=sorted(tmp.glob(f'{kind}_{part}_*.parquet'))
                if not pp:break
                a=pd.concat([pd.read_parquet(p) for p in pp],ignore_index=True);a[kind]=a[kind].astype('string')
                a=a.groupby(['cid','date',kind],observed=True)[['sum','size']].sum().reset_index()
                amounts=a.pivot(index=['cid','date'],columns=kind,values='sum').reindex(columns=vocab).fillna(0.)
                total=amounts.sum(axis=1); share=amounts.div(total,axis=0);share.columns=[f'{kind}_share_{x}' for x in vocab]
                share[f'state_{kind}']=np.argmax(amounts.to_numpy(),axis=1).astype('int16')
                if kind=='group':share['total_amt']=total;share['tx_count']=a.groupby(['cid','date'])['size'].sum().reindex(share.index)
                tables.append(share.reset_index())
            if len(tables)==2:panels.append(tables[0].merge(tables[1],on=['cid','date'],validate='one_to_one'))
        panel=pd.concat(panels,ignore_index=True).sort_values(['cid','date']).reset_index(drop=True)
    # Exclude first/last calendar buckets only when coverage is incomplete.
    first_week=first.to_period('W-SUN').end_time.normalize();last_week=last.to_period('W-SUN').end_time.normalize()
    if trim_edges:
        if first.weekday()!=0:panel=panel.loc[panel.date.ne(first_week)]
        if last.weekday()!=6:panel=panel.loc[panel.date.ne(last_week)]
    panel=panel.reset_index(drop=True)
    if not panel.date.le(TRAIN_END).any() or not panel.date.gt(VAL_END).any(): raise ValueError('Need pre-2020 and post-cutoff data for the proposed split. Review actual coverage.')
    all_cids=pd.Index(panel.cid.unique());panel['client_code']=all_cids.get_indexer(panel.cid).astype('int32')
    panel['is_holdout_client']=((panel.cid.to_numpy(np.uint64)>>np.uint64(32))%np.uint64(4))==0
    # Baseline cohort: pre-period turnover / number of calendar months (not income). No future activity criterion.
    tr=panel.loc[panel.date.le(TRAIN_END)]; n_month=max(1,len(pd.period_range(tr.date.min(),TRAIN_END,freq='M')))
    turnover=tr.groupby('client_code').total_amt.sum()/n_month
    edges=np.quantile(turnover.to_numpy(),[.2,.4,.6,.8]); strat=np.searchsorted(edges,turnover.to_numpy(),side='right')+1
    strata=pd.Series(strat,index=turnover.index,dtype='int16');panel['stratum']=panel.client_code.map(strata).fillna(0).astype('int16')
    panel=panel.drop(columns='cid') # client_code still local; never share parquet
    for c in [c for c in panel if '_share_' in c]:panel[c]=panel[c].astype('float32')
    assert not panel.duplicated(['client_code','date']).any();assert panel.total_amt.gt(0).all()
    for kind in STATE_COLS:assert np.allclose(panel[[f'{kind}_share_{x}' for x in STATE_COLS[kind][1]]].sum(axis=1),1,atol=1e-5)
    panel.to_parquet(RUN/'panel_private.parquet',index=False)
    meta={**totals,**RUN_SETTINGS,'sample_fraction':sample,'exclude_money':exclude_money,'trim_edges':trim_edges,'n_clients':int(panel.client_code.nunique()),'client_weeks':len(panel),'start':str(panel.date.min().date()),'end':str(panel.date.max().date()),'train_end':str(TRAIN_END.date()),'validation_end':str(VAL_END.date()),'seed':SEED,'state_groups':len(GROUPS),'state_values':len(VALUES),'preperiod_months':n_month}
    (RUN/'manifest_private.json').write_text(json.dumps(meta,indent=2)); (OUT/'00_data_summary.json').write_text(json.dumps(meta,indent=2))
    print('Panel prepared:',meta['n_clients'],'clients;',meta['client_weeks'],'active weeks; range',meta['start'],meta['end'])
    return panel

def verify_run_settings():
    p=RUN/'manifest_private.json'
    if not p.exists(): raise FileNotFoundError('Run 00_prepare_bank_data first; missing manifest.')
    meta=json.loads(p.read_text())
    if any(meta.get(k)!=v for k,v in RUN_SETTINGS.items()):
        raise ValueError('Run settings differ from manifest. Use the same HD_FAST, HD_MIN_REPORT_CLIENTS and protocol version, or a new HD_RUN_DIR.')

def load_panel():
    p=RUN/'panel_private.parquet'
    if not p.exists():raise FileNotFoundError('Run 00_prepare_bank_data first. Expected '+str(p))
    verify_run_settings()
    return pd.read_parquet(p).sort_values(['client_code','date']).reset_index(drop=True)

def transitions(panel,kind):
    col,labels=STATE_COLS[kind]; g=panel.groupby('client_code',sort=False)
    prev=g[col].shift();gap=(panel.date-g.date.shift()).dt.days
    keep=gap.eq(7)&prev.notna();t=panel.loc[keep,['client_code','date','stratum',col]].copy()
    t['src']=prev.loc[keep].astype('int16').to_numpy();t=t.rename(columns={col:'dst'});t['month']=t.date.dt.month.astype('int8')
    t['period']=np.select([t.date.le(TRAIN_END),t.date.le(VAL_END)],['train','validation'],default='test')
    print(kind,'contiguous observed transitions:',len(t),'excluded non-consecutive pairs:',int((gap.notna()&gap.ne(7)).sum()))
    return t.reset_index(drop=True),len(labels)

def counts(t,k):return np.bincount(t.src.to_numpy(np.int64)*k+t.dst.to_numpy(np.int64),minlength=k*k).reshape(k,k)

def rownorm(a):return a/a.sum(axis=-1,keepdims=True)

def metrics_prob(p,y):
    prob=p[np.arange(len(y)),y];loss=-np.log2(np.clip(prob,1e-15,1));brier=(p*p).sum(1)-2*prob+1
    return loss,brier,(p.argmax(1)==y)

def forecast(panel,kind,alpha=1.,shrink=20.,n_boot=300):
    """Frozen train-only models: no refitting on val/test, target calendar week defines split."""
    t,k=transitions(panel,kind);tr=t[t.period.eq('train')];te=t[~t.period.eq('train')].reset_index(drop=True)
    if tr.empty or te.empty:raise ValueError('No contiguous transitions in train or evaluation.')
    n=int(panel.client_code.max())+1; a=counts(tr,k).astype(float);pool=rownorm(a+alpha);p0=(a.sum(0)+alpha)/(a.sum()+k*alpha)
    # State marginals from training active weeks; transition counts require a contiguous pair.
    pc=panel[panel.date.le(TRAIN_END)];col=STATE_COLS[kind][0]
    h=np.bincount(pc.client_code.to_numpy(np.int64)*k+pc[col].to_numpy(np.int64),minlength=n*k).reshape(n,k)
    personal=rownorm(h+shrink*p0)
    z=tr.client_code.to_numpy(np.int64)*k*k+tr.src.to_numpy(np.int64)*k+tr.dst.to_numpy(np.int64)
    u=np.bincount(z,minlength=n*k*k).reshape(n,k,k);personalP=rownorm(u+shrink*pool[None,:,:])
    monthP=np.stack([rownorm(counts(tr[tr.month.eq(m)],k)+shrink*pool) for m in range(1,13)])
    ids=te.client_code.to_numpy();src=te.src.to_numpy();dst=te.dst.to_numpy();month=te.month.to_numpy()-1
    models={'population_marginal':lambda q:np.broadcast_to(p0,(len(q),k)), 'population_markov':lambda q:pool[src[q]], 'personal_marginal':lambda q:personal[ids[q]], 'personal_markov':lambda q:personalP[ids[q],src[q]], 'seasonal_markov':lambda q:monthP[month[q],src[q]]}
    # causal historical cohort only, no individual predictions returned
    allidx=np.arange(len(te));segments={'validation':te.period.eq('validation').to_numpy(),'test_all':te.period.eq('test').to_numpy()}
    for year in sorted(te.loc[te.period.eq('test'),'date'].dt.year.unique()):segments[f'test_{year}']=(te.period.eq('test')&te.date.dt.year.eq(year)).to_numpy()
    for s in range(1,6):segments[f'test_stratum{s}']=(te.period.eq('test')&te.stratum.eq(s)).to_numpy()
    segments['test_unseen_client']=(te.period.eq('test')&te.stratum.eq(0)).to_numpy()
    rows=[];delta=[];rng=np.random.default_rng(SEED)
    for seg,mask in segments.items():
        ix=allidx[mask];nc=len(np.unique(ids[ix]))
        if nc<MIN_REPORT_CLIENTS or len(ix)==0:continue
        losses={}
        for name,f in models.items():
            loss,br,ac=metrics_prob(f(ix),dst[ix]);losses[name]=loss
            rows.append(dict(kind=kind,segment=seg,model=name,n_transitions=len(ix),n_clients=nc,log_loss_bits=loss.mean(),brier=br.mean(),accuracy=ac.mean()))
        for a,b in [('population_marginal','population_markov'),('personal_marginal','personal_markov'),('population_markov','personal_markov'),('population_markov','seasonal_markov')]:
            d=losses[a]-losses[b]; _,ind=np.unique(ids[ix],return_inverse=True);ds=np.bincount(ind,weights=d);ns=np.bincount(ind)
            boot=[]
            for _ in range(n_boot):
                idx=rng.integers(len(ds),size=len(ds));boot.append(ds[idx].sum()/ns[idx].sum())
            delta.append(dict(kind=kind,segment=seg,baseline=a,alternative=b,n_clients=nc,gain_bits=d.mean(),ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975)))
    return pd.DataFrame(rows),pd.DataFrame(delta)

def sequence_features(x,k):
    n,L=x.shape;h=np.stack([(x==s).mean(axis=1) for s in range(k)],axis=1); codes=x[:,:-1]*k+x[:,1:]
    j=np.bincount((codes+np.arange(n)[:,None]*k*k).ravel(),minlength=n*k*k).reshape(n,k*k)/(L-1)
    stay=(x[:,:-1]==x[:,1:]).mean(axis=1)[:,None]
    return h,stay,np.c_[h,j,stay]

def windows(panel,kind,L,max_per_client=3):
    col,klabels=STATE_COLS[kind]; k=len(klabels); records=[]
    rng=np.random.default_rng(SEED+L)
    for cid,g in panel.groupby('client_code',sort=False):
        dates=g.date.to_numpy();states=g[col].to_numpy(dtype=np.int64);phase=np.where(dates<=np.datetime64(TRAIN_END),0,np.where(dates<=np.datetime64(VAL_END),1,2))
        # Group split: deterministic 25% held-out clients; time split: pre-2020 train, after validation test.
        is_test=bool(g.is_holdout_client.iloc[0]);which=2 if is_test else 0
        breaks=np.r_[0,np.flatnonzero((np.diff(dates)!=np.timedelta64(7,'D'))|(np.diff(phase)!=0))+1,len(g)]
        candidates=[]
        for a,b in zip(breaks[:-1],breaks[1:]):
            if phase[a]!=which:continue
            for i in range(a,b-L+1,L):candidates.append(i)
        if len(candidates)>max_per_client:candidates=rng.choice(candidates,max_per_client,replace=False)
        for i in candidates:records.append((int(cid),is_test,states[i:i+L]))
    if not records:return None
    return np.array([a for a,_,_ in records]),np.array([b for _,b,_ in records]),np.stack([x for _,_,x in records]),k

def order_benchmark(panel,kind,lengths=(4,8,16,32)):
    rows=[];rng=np.random.default_rng(SEED)
    for L in lengths:
        data=windows(panel,kind,L)
        if data is None:continue
        ids,test,x,k=data;nt=len(np.unique(ids[test]));ntr=len(np.unique(ids[~test]))
        if min(nt,ntr)<MIN_REPORT_CLIENTS:continue
        for alt in ('permutation','reversal'):
            y=np.stack([rng.permutation(a) for a in x]) if alt=='permutation' else x[:,::-1].copy()
            f0=sequence_features(x,k);f1=sequence_features(y,k)
            # Invariants: each paired window has the identical histogram; reversal preserves stay statistic.
            assert np.array_equal(f0[0],f1[0]);
            if alt=='reversal':assert np.array_equal(f0[1],f1[1])
            labels=np.r_[np.zeros(len(x),int),np.ones(len(x),int)];idx=np.r_[test,test]
            for i,name in enumerate(('histogram_logit','self_transition_logit','transition_logit')):
                xx=np.r_[f0[i],f1[i]];clf=LogisticRegression(C=1,max_iter=500).fit(xx[~idx],labels[~idx]);p=clf.predict_proba(xx[idx])[:,1];n=int(test.sum());p0,p1=p[:n],p[n:]
                pair=(p1>p0)+.5*(p1==p0);_,ind=np.unique(ids[test],return_inverse=True);s=np.bincount(ind,weights=pair);c=np.bincount(ind);boot=[]
                for _ in range(200):
                    q=rng.integers(len(s),size=len(s));boot.append(s[q].sum()/c[q].sum())
                rows.append(dict(kind=kind,window=L,alternative=alt,model=name,n_train_clients=ntr,n_test_clients=nt,n_test_pairs=n,auc=roc_auc_score(labels[idx],p),paired_accuracy=pair.mean(),paired_ci_low=np.quantile(boot,.025),paired_ci_high=np.quantile(boot,.975),identical_sequence_fraction=np.mean(np.all(x[test]==y[test],axis=1))))
    return pd.DataFrame(rows)

def injection_benchmark(panel,kind):
    """Paired semi-synthetic change: permute the second half of a real 32-week block.
    Train on clean pre-2020 windows and evaluate disjoint later clients. The same suffix
    multiset, magnitude of alteration is not interpreted as a real economic event.
    A detector uses only baseline prefix and observations through the current week.
    """
    L=32; cp=16; data=windows(panel,kind,L,max_per_client=1)
    if data is None:return pd.DataFrame()
    ids,test,x,k=data
    # Fixed disjoint sample for the more expensive path-level benchmark.
    sel_rng=np.random.default_rng(SEED+807); limit=2000 if not FAST else 100
    chosen=np.r_[sel_rng.choice(np.flatnonzero(~test),min(limit,int((~test).sum())),replace=False),sel_rng.choice(np.flatnonzero(test),min(limit,int(test.sum())),replace=False)]
    ids,test,x=ids[chosen],test[chosen],x[chosen];nt=len(np.unique(ids[test]));ntr=len(np.unique(ids[~test]))
    if min(nt,ntr)<MIN_REPORT_CLIENTS:return pd.DataFrame()
    rng=np.random.default_rng(SEED+808); bad=x[test].copy()
    for i in range(len(bad)):bad[i,cp:]=rng.permutation(bad[i,cp:])
    def per_path(z):
        rows=np.zeros((len(z),L-cp,3));
        for i,v in enumerate(z):
            ref=v[:cp];rh=np.bincount(ref,minlength=k)+.5;rc=np.bincount(ref[:-1]*k+ref[1:],minlength=k*k).reshape(k,k)+.5;rp=rownorm(rc);rs=(ref[:-1]==ref[1:]).mean()
            for j,t in enumerate(range(cp,L)):
                # last 4 transitions, ending in current observation; prefix is frozen.
                cur=v[max(0,t-4):t+1]; ch=np.bincount(cur,minlength=k)+.5;cs=(cur[:-1]==cur[1:]).mean()
                cc=np.bincount(cur[:-1]*k+cur[1:],minlength=k*k).reshape(k,k)+.5; w=cc.sum(1)/cc.sum();q=rownorm(cc)
                rows[i,j]=[js(rh,ch),max(0.,rs-cs),sum(w[a]*js(rp[a],q[a]) for a in range(k))]
        return rows
    cal=per_path(x[~test]);clean=per_path(x[test]);injected=per_path(bad);rows=[]
    for i,name in enumerate(('occupancy_js','persistence_drop','conditional_transition_js')):
        th=float(np.quantile(cal[:,:,i].max(1),.95)); a=clean[:,:,i]>th;b=injected[:,:,i]>th;dc=a.any(1);di=b.any(1); delay=np.where(di,np.argmax(b,axis=1),L-cp)
        rows.append(dict(kind=kind,model=name,n_calibration_clients=ntr,n_test_clients=nt,n_test_pairs=int(test.sum()),window=L,change_index=cp,nominal_path_false_alarm=.05,actual_clean_false_alarm=dc.mean(),injected_detection_rate=di.mean(),paired_gain=(di.astype(float)-dc.astype(float)).mean(),uncensored_median_delay=(float(np.median(delay[di])) if di.any() else np.nan),censored_mean_delay=delay.mean(),unchanged_suffix_fraction=np.mean(np.all(x[test,cp:]==bad[:,cp:],axis=1))))
    return pd.DataFrame(rows)

def js(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float);a=a/a.sum();b=b/b.sum();m=.5*(a+b)
    return float((rel_entr(a,m).sum()+rel_entr(b,m).sum())/(2*np.log(2)))

def shock_benchmark(panel,kind):
    """Retrospective calendar diagnostics, not a causal lockdown estimator.
    Fixed pre-2020 seasonal baseline, 2019 placebo uses 2018 only. Full week endpoints.
    Equal-client average share and occupancy rather than raw spending sum.
    """
    t,k=transitions(panel,kind);col,labels=STATE_COLS[kind];rows=[]
    share_cols=[f'{kind}_share_{x}' for x in labels]
    strata=['all','pre_cohort']+[f'Q{i}' for i in range(1,6)]
    def mask(s,st):
        if st=='all':return np.ones(len(s),bool)
        if st=='pre_cohort':return s.stratum.gt(0)
        return s.stratum.eq(int(st[1:]))
    for st in strata:
        p=panel.loc[mask(panel,st)]; tr=t.loc[mask(t,st)]; tg={d:q for d,q in tr.groupby('date')}; agg={}
        for date,g in p.groupby('date'):
            if date not in tg:continue
            q=tg[date];nc=g.client_code.nunique();nt=q.client_code.nunique()
            if min(nc,nt)<MIN_REPORT_CLIENTS:continue
            agg[date]=(np.bincount(g[col].to_numpy(),minlength=k),counts(q,k),g[share_cols].sum().to_numpy(),nc,nt)
        for date,(a,c,s,nc,nt) in agg.items():
            year=date.year;week=int(date.isocalendar().week)
            if year<2019 or (year==2019 and st!='all'):continue
            # Cohort strata frozen at end-2019; skip 2019 placebo for those strata.
            years=[2018] if year==2019 else [2018,2019]
            ref=[v for d,v in agg.items() if d.year in years and min(abs(int(d.isocalendar().week)-week),53-abs(int(d.isocalendar().week)-week))<=2]
            if not ref:continue
            b=sum(v[0] for v in ref);e=sum(v[1] for v in ref);rs=sum(v[2] for v in ref)
            a=a+.5;b=b+.5;c=c+.5;e=e+.5;pc=rownorm(c);pe=rownorm(e);weight=c.sum(1)/c.sum();cond=sum(weight[i]*js(pc[i],pe[i]) for i in range(k))
            row=dict(kind=kind,year=year,week=week,stratum=st,n_clients=nc,n_transition_clients=nt,occupancy_js=js(a,b),joint_transition_js=js(c.ravel(),e.ravel()),conditional_transition_js=cond,mean_share_js=js(s,rs))
            row['phase']='before' if 8<=week<=13 else 'shock_window' if 14<=week<=19 else 'after' if 20<=week<=25 else 'new_year' if week in (1,2,52,53) else 'other'
            rows.append(row)
    weekly=pd.DataFrame(rows)
    if weekly.empty:return weekly,weekly
    cols=['occupancy_js','joint_transition_js','conditional_transition_js','mean_share_js']
    summary=weekly.groupby(['kind','year','stratum','phase'],as_index=False)[cols].mean();n=weekly.groupby(['kind','year','stratum','phase'],as_index=False).size().rename(columns={'size':'n_weeks'});summary=summary.merge(n)
    return weekly,summary

def simulate_stationary(P,Q,k,horizons,n_panels,m,rng):
    """Each independent population is one replicate, with m IID clients, same stationary law."""
    pi=np.full(k,1/k)
    for _ in range(5000):
        new=pi@P
        if np.max(np.abs(new-pi))<1e-14:pi=new;break
        pi=new
    assert np.max(np.abs(pi@Q-pi))<1e-9
    n=n_panels*m;L=max(horizons)
    def get(R):
        x=np.empty((n,L),dtype=np.int16);x[:,0]=rng.choice(k,n,p=pi);cdf=np.cumsum(R,axis=1)
        for j in range(1,L):x[:,j]=np.minimum((rng.random((n,1))>cdf[x[:,j-1]]).sum(1),k-1)
        return x
    x0=get(P);x1=get(Q);labels=np.r_[np.zeros(n_panels,int),np.ones(n_panels,int)];train,test=train_test_split(np.arange(len(labels)),test_size=.5,stratify=labels,random_state=SEED)
    out=[];logq=np.log(Q/P)
    # Model features pool exact state/transition counts across m members; no individual record exported.
    for L in horizons:
        def make(x):
            z=x[:,:L];h,stay,full=sequence_features(z.astype(np.int64),k);codes=z[:,:-1].astype(np.int64)*k+z[:,1:];ll=logq.ravel()[codes].sum(1).reshape(n_panels,m).sum(1)
            return [a.reshape(n_panels,m,-1).mean(1) for a in (h,stay,full)],ll
        f0,ll0=make(x0);f1,ll1=make(x1)
        for i,name in enumerate(('histogram_rf','self_transition_logit','transition_logit')):
            X=np.r_[f0[i],f1[i]]
            model=RandomForestClassifier(n_estimators=60,min_samples_leaf=8,random_state=SEED,n_jobs=2) if i==0 else LogisticRegression(C=1,max_iter=400)
            p=model.fit(X[train],labels[train]).predict_proba(X[test])[:,1];out.append((L,name,roc_auc_score(labels[test],p)))
        out.append((L,'oracle_llr',roc_auc_score(labels[test],np.r_[ll0,ll1][test])))
    return out

def calibrated_benchmark(panel,kind):
    t,k=transitions(panel,kind);tr=t[t.period.eq('train')];a=counts(tr,k).astype(float);P=rownorm(a+.5);pi=np.ones(k)/k
    for _ in range(5000):
        new=pi@P
        if np.max(np.abs(new-pi))<1e-14:pi=new;break
        pi=new
    independent=np.tile(pi,(k,1)); rev=(P.T*pi[None,:])/pi[:,None];rev=rownorm(rev)
    assert np.allclose(pi@rev,pi,atol=1e-9)
    regimes={'null':P,'weaken_25':.75*P+.25*independent,'weaken_50':.5*P+.5*independent,'independent':independent,'reverse':rev}
    horizons=[4,8,16,32,64] if not FAST else [4,8]; sizes=[1,10,50] if not FAST else [1,3]; seeds=range(3) if not FAST else range(1);npanels=240 if not FAST else 60
    rows=[]
    for i,(name,Q) in enumerate(regimes.items()):
        for m in sizes:
            for seed in seeds:
                rng=np.random.default_rng(SEED+100*i+10*m+seed)
                for L,model,auc in simulate_stationary(P,Q,k,horizons,npanels,m,rng):rows.append(dict(kind=kind,alternative=name,clients=m,window=L,replicate=seed,model=model,auc=auc,n_test_populations=npanels))
    raw=pd.DataFrame(rows)
    return raw.groupby(['kind','alternative','clients','window','model'],as_index=False).agg(auc_mean=('auc','mean'),auc_sd=('auc','std'),replicates=('auc','size'),n_test_populations=('n_test_populations','first'))

RETURN_FILES=('00_data_summary.json','01_forecast_metrics.csv','01_forecast_gain.csv','02_order_benchmark.csv','02_injection_benchmark.csv','03_shock_weekly.csv','03_shock_summary.csv','04_calibrated_benchmark.csv')

def make_return_bundle():
    # Fixed allowlist; never recursively archive a run directory. Review before sharing.
    verify_run_settings()
    missing=[f for f in RETURN_FILES if not (OUT/f).exists()]
    if missing:raise FileNotFoundError('Missing outputs: '+', '.join(missing))
    out=RUN/'results_to_return.zip'
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
        for f in RETURN_FILES:z.write(OUT/f,f)
    with zipfile.ZipFile(out) as z:assert set(z.namelist())==set(RETURN_FILES) and z.testzip() is None
    print('Local aggregate bundle created:',out, '\nReview under your data-sharing policy before returning. No records, client IDs, matrices, or notebook outputs are included.')
    return out
