"""Optional export for the selected Random Forest, checks equivalence to model.json."""
from train import *
import pickle
from sklearn.ensemble import RandomForestClassifier
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=HERE/'data')
    data=parser.parse_args().data
    m=json.loads((HERE/'model.json').read_text())
    assert m['type']=='RandomForest'
    with open(HERE/'split.csv') as fd:dev={r['Video'] for r in csv.DictReader(fd) if r['subset']=='dev'}
    with open(data/'videos_lameness_scores.csv',encoding='utf-8-sig') as fd:rows=list(csv.DictReader(fd))
    fs=[extract(read(data/'videos_keypoints'/(r['Video']+'.csv')))[0] for r in rows]
    mat=np.array([[f[k] for k in m['features']] for f in fs])
    y=np.array([int(r['hard_vote'])>=2 for r in rows],int)
    mask=np.array([r['Video'] in dev for r in rows])
    clf=RandomForestClassifier(n_estimators=260,min_samples_leaf=3,max_features='sqrt',random_state=728,n_jobs=1).fit(mat[mask],y[mask])
    clf.sauqadam_features_=m['features']
    clf.sauqadam_threshold_=m['threshold']
    payload=pickle.dumps(clf)
    copied=pickle.loads(payload)
    delta=np.max(np.abs(copied.predict_proba(mat)[:,1]-np.array([score(m,f,None) for f in fs])))
    print('max score difference:',delta)
    assert delta<1e-7
    (HERE/'model.pkl').write_bytes(payload)
