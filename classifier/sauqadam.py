"""SauQadam • single passage, T-LEAP coordinates -> review flag. Requires NumPy."""
from pathlib import Path
import argparse, csv, json, sys, contextlib
import numpy as np

HERE = Path(__file__).resolve().parent
PARTS = ['LFHoof','RFHoof','LHHoof','RHHoof','Nose','HeadTop','Spine1','Spine2','Spine3']
COLS = [part+'_'+c for part in PARTS for c in 'xy']

def read(path):
    with (contextlib.nullcontext(path) if hasattr(path,'read') else open(path, encoding='utf-8-sig',newline='')) as f:
        rows=list(csv.DictReader(f))
    if not 60<=len(rows)<=450: raise ValueError("Expected 60–450 frames of a single passage")
    if not set(['frame',*COLS])<=set(rows[0]): raise ValueError("Missing T-LEAP columns. See example.csv")
    a=np.array([[float(r[k]) for k in ['frame',*COLS]] for r in rows])
    if not np.isfinite(a).all() or not np.all(np.diff(a[:,0])==1): raise ValueError("Missing or disordered frames")
    # Match the original browser's Math.round at exact half cents. NumPy's
    # ties-to-even changes back_tilt_range enough to flip one tree on passage 090.
    scaled=a[:,1:].reshape(-1,9,2)*100
    lower=np.floor(scaled)
    p=(lower+(scaled-lower>=.5))/100
    # Coordinates are in pixels. x grows to the right, y downwards.
    height=np.median(p[:,:4,1])-np.median(p[:,6:8,1])
    if height<=0 or np.median(p[:,6,0]-p[:,7,0])<.3*height or p[-1,8,0]-p[0,8,0]<height:
        raise ValueError("Expected a left-to-right walk with visible hooves and back")
    # Correct rare single-frame jumps using a five-frame median.
    smooth=np.median(np.lib.stride_tricks.sliding_window_view(
        np.pad(p,((2,2),(0,0),(0,0)),mode='edge'),5,axis=0),axis=-1)
    return smooth/height

def extract(p):
    x,y=p[:,:,0],p[:,:,1]
    f={}
    def amp(a): return np.percentile(a,95)-np.percentile(a,5)
    def stats(name,a):
        f[name+'_median']=np.median(a)
        f[name+'_range']=amp(a)
        f[name+'_sd']=np.std(a)
    span=x[:,6]-x[:,7]
    rel=(x[:,8]-x[:,7])/np.maximum(.15,span)
    arch=(y[:,7]+(y[:,6]-y[:,7])*rel-y[:,8])/np.maximum(.15,span)
    stats('arch',arch)
    stats('back_tilt',y[:,6]-y[:,7])
    stats('head_height',y[:,5]-y[:,6])
    stats('nose_height',y[:,4]-y[:,6])
    stats('head_forward',x[:,5]-x[:,6])
    stats('neck',y[:,5]-2*y[:,6]+y[:,8])
    stats('head_angle',x[:,4]-x[:,5])
    stats('body_span',span)
    for i in [4,5,6,7,8]:
        detrend=y[:,i]-np.polyval(np.polyfit(np.arange(len(p)),y[:,i],1),np.arange(len(p)))
        f['vertical_'+str(i)]=amp(detrend)
        f['motion_'+str(i)]=np.std(detrend[4:]-detrend[:-4])
    speed=(x[10:,8]-x[:-10,8])/10
    stats('speed',speed)
    f['speed_avg']=(x[-1,8]-x[0,8])/(len(p)-1)
    # Position relative to the moving torso. No cow ID or absolute frame index used.
    leg=x[:,:4]-x[:,8:9]
    def hoof(i):
        v=(x[4:,i]-x[:-4,i])/4
        travel=leg[:,i]
        return np.array([amp(travel),np.std(travel),amp(y[:,i]),np.std(y[:,i]),
            np.mean(v<.012),np.quantile(v,.90),np.median(travel),np.std(v)])
    for name,i,j in [('front',0,1),('rear',2,3)]:
        a,b=hoof(i),hoof(j)
        for k,key in enumerate(['reach','spread','lift','lift_sd','stance','swing','placement','velocity_sd']):
            f[name+'_'+key]=(a[k]+b[k])/2
            f[name+'_asym_'+key]=abs(a[k]-b[k])
        stats(name+'_separation',abs(leg[:,i]-leg[:,j]))
    for name,i,j in [('left',0,2),('right',1,3)]:
        stats(name+'_gap',leg[:,i]-leg[:,j])
    q=p-p[:,8:9,:]
    q[:,8,0]=np.gradient(x[:,8])
    q[:,8,1]=y[:,8]-np.median(y[:,8])
    seq=np.stack([np.interp(np.linspace(0,1,80),np.linspace(0,1,len(q)),c)
                  for c in q.reshape(len(q),-1).T],axis=1)
    return f,seq

def sigmoid(v): return 1/(1+np.exp(-np.clip(v,-60,60)))

def score(model,f,seq):
    typ=model['type']
    if typ=='BiLSTM':
        z=np.clip((seq-model['mean'])/model['scale'],-5,5)
        weights={k:np.asarray(v) for k,v in model['weights'].items()}
        states=[]
        for direction in ['', '_reverse']:
            h=np.zeros(model['width']); c=h.copy(); history=[]
            for row in (z if not direction else z[::-1]):
                v=weights['weight_ih_l0'+direction]@row+weights['weight_hh_l0'+direction]@h+weights['bias_ih_l0'+direction]+weights['bias_hh_l0'+direction]
                i,b,g,o=np.split(v,4)
                c=sigmoid(b)*c+sigmoid(i)*np.tanh(g)
                h=sigmoid(o)*np.tanh(c)
                history.append(h)
            states.extend(np.mean(history,axis=0))
        return float(sigmoid(weights['out']@states+weights['bias']))
    arr=np.asarray([f[k] for k in model['features']])
    if typ=='Logistic':
        return float(sigmoid(((arr-model['mean'])/model['scale'])@model['coef']+model['bias']))
    vals=[]
    arr=arr.astype(np.float32)
    for tree in model['trees']:
        i=0
        while tree[i][0]>=0:
            j,threshold,a,b=tree[i]
            i=a if float(arr[j])<=threshold else b
        vals.append(tree[i][1])
    if typ=='GradientBoosting': return float(sigmoid(model['bias']+model['lr']*sum(vals)))
    return float(np.mean(vals))

def predict(path,model_path=HERE/'model.json'):
    m=json.loads(Path(model_path).read_text(encoding='utf8'))
    v=score(m,*extract(read(path)))
    return {'score':round(v,5),'threshold':m['threshold'],'flag_for_review':bool(v>=m['threshold']),
            'target':'hard_vote >= 2','model':m['type']}

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('csv_file')
    ap.add_argument('--model',default=HERE/'model.json')
    args=ap.parse_args()
    try: print(json.dumps(predict(args.csv_file,args.model)))
    except (OSError,ValueError,TypeError,KeyError,csv.Error) as err:
        print(json.dumps({'error':str(err),'flag_for_review':None}),file=sys.stderr)
        sys.exit(2)
