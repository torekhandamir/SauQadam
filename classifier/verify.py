"""Replay every test case and fail fast if scores, decisions or cow groups have changed."""
from sauqadam import HERE, predict
import argparse, csv
from collections import Counter

def rows(path):
    with open(path,encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',default=HERE/'data',type=type(HERE))
    a=ap.parse_args()
    splits=rows(HERE/'split.csv')
    dev={r['ID'] for r in splits if r['subset']=='dev'}
    test={r['ID'] for r in splits if r['subset']=='test'}
    assert len(test)==21 and len(dev)==77 and not dev&test
    scores={r['Video']:r for r in rows(a.data/'videos_lameness_scores.csv')}
    results=rows(HERE/'holdout.csv')
    assert len(results)==54 and {r['Video'] for r in results}=={r['Video'] for r in splits if r['subset']=='test'}
    counts=Counter()
    for row in results:
        video=row['Video']
        orig=scores[video]
        assert orig['ID']==row['ID'] and orig['ID'] in test and orig['hard_vote']==row['hard_vote']
        truth=int(orig['hard_vote'])>=2
        out=predict(a.data/'videos_keypoints'/(video+'.csv'))
        flag=out['flag_for_review']
        status=('T' if flag==truth else 'F')+('P' if flag else 'N')
        assert abs(out['score']-float(row['score']))<1e-5 and row['result']==status, video
        counts[status]+=1
    print('Verified',dict(counts),'accuracy:',(counts['TP']+counts['TN'])/len(results))
