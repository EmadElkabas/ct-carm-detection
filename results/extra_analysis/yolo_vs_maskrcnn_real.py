import sys; sys.path.insert(0,'.')
import csv,numpy as np,real_test as R; from pathlib import Path; from real_test_views import load_scenes,load_predictions; import tempfile,io,contextlib
y=list(csv.DictReader(open('results/real_test/table.csv'))); k=list(csv.DictReader(open('results/real_test_maskrcnn/table.csv')))
y=[r for r in y if r['method']=='baseline' and r['seed']=='0']; G='with screws, without 0002/0009'
def get(T,tr,te,g): r=[x for x in T if (x['trained on'],x['tested on'],x['group'])==(tr,te,g)]; assert len(r)==1; return r[0]
def val(r,c): return float(r[c])/(int(r['images']) if c.startswith('false') else 1)
C=('recall','mAP50','mAP50-95','false detections','angle error median [deg]','angle error 90% [deg]','angle below 5 deg')
print('order',C)
for tr in R.STYLES:
    for te in R.STYLES: print(tr,'->',te,[f'{val(get(y,tr,te,G),c):.2f}|{val(get(k,tr,te,G),c):.2f}' for c in C],'no screws false',f"{val(get(y,tr,te,'without screws'),C[3]):.2f}|{val(get(k,tr,te,'without screws'),C[3]):.2f}")
f=lambda T,own:[np.nanmean([val(get(T,a,b,G),c) for a in R.STYLES for b in R.STYLES if (a==b)==own]) for c in C]
for own in(True,False): print('MEAN own' if own else 'MEAN other',np.round(f(y,own),2),np.round(f(k,own),2))
nm=lambda T:[np.mean([val(get(T,a,b,G),c) for a in('raw','processed','average') for b in R.STYLES if a!=b]) for c in C]
print('MEAN other without max-trained',np.round(nm(y),2),np.round(nm(k),2))
for p in('0002','0009','0012'): print(p,'own',{a:[f'{val(get(y,a,a,p),c):.2f}|{val(get(k,a,a,p),c):.2f}' for c in C[:5]] for a in R.STYLES})
pat=sorted({r['group'] for r in y if r['group'].isdigit()})
for a in R.STYLES: print('false types own, all 14',a,{t:tuple(round(sum(float(get(T,a,a,p)['false: '+t]) for p in pat)/168,2) for T in(y,k)) for t in R.FALSE})
# saved predictions repeat the table
sc,cov=load_scenes(Path('results/real_test'),R.PATIENTS); P={f'{s}_maskrcnn_seed0':load_predictions(Path('results/real_test_maskrcnn'),f'{s}_maskrcnn_seed0',len(sc)) for s in R.STYLES}
with tempfile.TemporaryDirectory() as t, contextlib.redirect_stdout(io.StringIO()):
    R.report(sc,cov,P,{'0000','0001','0002','0004','0008','0009','0012'},Path(t)); n=list(csv.DictReader(open(Path(t)/'table.csv')))
print('table repeated from saved predictions:',len(n)==len(k) and all(a[c]==b[c] for a,b in zip(k,n) for c in a if a[c]!=''))
import json; z=json.load(open('real_test_frozen.json')); print('frozen unchanged',all(z[q]==v for q,v in R.fingerprints().items()))
for st in R.STYLES: print('sim own',st,[round(json.load(open(f'results/{pre}{st}_baseline_seed0.json'))[st]['pelvic'][c],2) for pre in('','maskrcnn_') for c in('recall','mAP50-95','false per image','angle error median [deg]')])
