"""Build the candidate models and run the locked grouped holdout once per reproducible run."""
import argparse, csv, json, platform, hashlib
from pathlib import Path
import numpy as np
import sklearn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
import torch
from torch import nn
from sauqadam import read, extract, score, HERE

def metrics(y,p,t):
    z=p>=t
    tp,fp,tn,fn=[int(v.sum()) for v in [z&(y==1),z&(y==0),~z&(y==0),~z&(y==1)]]
    rec=tp/max(tp+fn,1); spec=tn/max(tn+fp,1)
    return dict(threshold=float(t),TP=tp,FP=fp,TN=tn,FN=fn,accuracy=(tp+tn)/len(y),
        precision=tp/max(tp+fp,1),recall=rec,specificity=spec,balanced_accuracy=(rec+spec)/2,
        f1=2*tp/max(2*tp+fp+fn,1))
def full(y,p,t):
    return {**metrics(y,p,t),'roc_auc':float(roc_auc_score(y,p)),'average_precision':float(average_precision_score(y,p))}
def tree(est,regress):
    a=est.tree_
    return [[int(a.feature[j]),float(a.threshold[j]),int(a.children_left[j]),int(a.children_right[j])]
            if a.feature[j]>=0 else [-1,float(a.value[j,0,0] if regress else a.value[j,0,1]/a.value[j,0].sum())]
            for j in range(a.node_count)]
def run(name,a,b,x,seq,y,features):
    d={'type':name,'features':features}
    seed=728
    if name=='BiLSTM':
        torch.manual_seed(seed)
        avg=seq[a].mean((0,1));std=np.maximum(seq[a].std((0,1)),1e-5)
        data=torch.tensor(np.clip((seq-avg)/std,-5,5),dtype=torch.float32)
        targets=torch.tensor(y,dtype=torch.float32)
        rec=nn.LSTM(seq.shape[-1],16,batch_first=True,bidirectional=True)
        out=nn.Linear(32,1)
        opt=torch.optim.AdamW([*rec.parameters(),*out.parameters()],lr=.005,weight_decay=.01)
        loss=nn.BCEWithLogitsLoss()
        def pred(ids):return out(rec(data[ids])[0].mean(1)).flatten()
        for epoch in range(18):
            for idx in torch.as_tensor(a)[torch.randperm(len(a))].split(32):
                opt.zero_grad();l=loss(pred(idx),targets[idx]);l.backward();opt.step()
        with torch.no_grad():
            vals=pred(b).sigmoid().numpy()
            weights={k:v.tolist() for k,v in rec.state_dict().items()}
            weights.update(out=out.weight[0].tolist(),bias=out.bias.item())
            d.update(weights=weights,width=16,mean=avg.tolist(),scale=std.tolist())
        return vals,d
    if name=='Logistic':
        sc=StandardScaler().fit(x[a])
        fit=LogisticRegression(C=.05,max_iter=1500).fit(sc.transform(x[a]),y[a])
        d.update(mean=sc.mean_.tolist(),scale=sc.scale_.tolist(),coef=fit.coef_[0].tolist(),bias=fit.intercept_[0])
        return fit.predict_proba(sc.transform(x[b]))[:,1],d
    if name=='GradientBoosting':
        fit=GradientBoostingClassifier(n_estimators=80,max_depth=2,min_samples_leaf=8,learning_rate=.05,random_state=seed).fit(x[a],y[a])
        prev=y[a].mean()
        d.update(bias=np.log(prev/(1-prev)),lr=fit.learning_rate,trees=[tree(t,True) for t in fit.estimators_[:,0]])
    else:
        cl=RandomForestClassifier if name=='RandomForest' else ExtraTreesClassifier
        fit=cl(n_estimators=260,min_samples_leaf=3,max_features='sqrt',random_state=seed,n_jobs=1).fit(x[a],y[a])
        d['trees']=[tree(t,False) for t in fit.estimators_]
    return fit.predict_proba(x[b])[:,1],d

def ci(y,p,t,g):
    rng=np.random.default_rng(882)
    groups=[np.flatnonzero(g==i) for i in np.unique(g)]
    rows=[]
    for _ in range(3000):
        idx=np.concatenate([groups[j] for j in rng.integers(len(groups),size=len(groups))])
        if len(set(y[idx]))==2:rows.append(metrics(y[idx],p[idx],t))
    return {key:np.percentile([r[key] for r in rows],[2.5,97.5]).tolist()
            for key in ['accuracy','precision','recall','specificity','f1','balanced_accuracy']}

def main(data,dest):
    torch.set_num_threads(1)
    dest.mkdir(exist_ok=True,parents=True)
    with open(data/'videos_lameness_scores.csv',encoding='utf-8-sig') as fd:
        rows=list(csv.DictReader(fd))
    assert len(rows)==len({r['Video'] for r in rows})==272
    g=np.array([int(r['ID']) for r in rows]);y=np.array([int(r['hard_vote'])>1 for r in rows],int)
    files=[data/'videos_keypoints'/(r['Video']+'.csv') for r in rows]
    pairs=[extract(read(f)) for f in files]
    names=list(pairs[0][0])
    x=np.array([list(f.values()) for f,_ in pairs]);seq=np.stack([s for _,s in pairs])
    assert np.isfinite(x).all() and np.isfinite(seq).all() and len(set(g))==98
    assert len({hashlib.sha256(s.tobytes()).hexdigest() for s in seq})==len(seq)
    # Fixed split 4/5 includes all observed grades, chosen from label distribution only.
    dev,test=list(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(x,y,g))[3]
    assert not set(g[dev]) & set(g[test])
    split=list(StratifiedGroupKFold(4,shuffle=True,random_state=363).split(x[dev],y[dev],g[dev]))
    candidates=['Logistic','RandomForest','ExtraTrees','GradientBoosting','BiLSTM']
    cv={}; folds=np.zeros(len(y),int)
    for name in candidates:
        v=np.full(len(dev),np.nan)
        for k,(a,b) in enumerate(split):
            assert not set(g[dev[a]]) & set(g[dev[b]])
            folds[dev[b]]=k+1
            v[b],_=run(name,dev[a],dev[b],x,seq,y,names)
        assert np.isfinite(v).all()
        trial=[metrics(y[dev],v,k/100) for k in range(25,76)]
        m=max(trial,key=lambda r:(r['specificity']>=.6,r['f1'],r['balanced_accuracy'],-abs(.5-r['threshold'])))
        cv[name]=full(y[dev],v,m['threshold'])
        print(name,cv[name],flush=True)
    win=max(cv,key=lambda name:(cv[name]['specificity']>=.6,cv[name]['f1'],cv[name]['balanced_accuracy']))
    t=cv[win]['threshold']
    raw,d=run(win,dev,test,x,seq,y,names)
    d.update(threshold=t,target="hard_vote >= 2",version=1)
    path=dest/'model.json'
    path.write_text(json.dumps(d,separators=(',',':'),allow_nan=False),encoding='utf8')
    model=json.loads(path.read_text())
    pred=np.array([score(model,*pairs[i]) for i in test])
    diff=float(np.max(np.abs(pred-raw)))
    assert diff<1e-5 and np.array_equal(pred>=t,raw>=t), diff
    stats=dict(selected=win,validation=cv,holdout=full(y[test],pred,t),ci95=ci(y[test],pred,t,g[test]),
        n_dev=len(dev),n_test=len(test),dev_cows=len(set(g[dev])),test_cows=len(set(g[test])),overlap=0,
        per_grade={str(j):{'n':len(q),'flagged':int((pred[q]>=t).sum())}
                   for j in range(1,5) for q in [[k for k,i in enumerate(test) if int(rows[i]['hard_vote'])==j]]},
        export_max_delta=diff,python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,sklearn=sklearn.__version__)
    (dest/'metrics.json').write_text(json.dumps(stats,indent=2,allow_nan=False))
    with open(dest/'holdout.csv','w',newline='') as fd:
        w=csv.writer(fd);w.writerow(['Video','ID','hard_vote','actual','score','predicted','result'])
        for i,v in zip(test,pred):
            flag=int(v>=t)
            w.writerow([rows[i]['Video'],g[i],rows[i]['hard_vote'],y[i],round(v,7),flag,('T' if flag==y[i] else 'F')+('P' if flag else 'N')])
    with open(dest/'split.csv','w',newline='') as fd:
        w=csv.writer(fd);w.writerow(['Video','ID','subset','validation_fold'])
        for i,r in enumerate(rows): w.writerow([r['Video'],g[i],'dev' if folds[i] else 'test',folds[i] or ''])
    print(win,stats['holdout'],stats['ci95'],stats['per_grade'],diff)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,default=HERE/'data')
    ap.add_argument('--out',type=Path,default=HERE/'retrained')
    a=ap.parse_args();main(a.data,a.out)
