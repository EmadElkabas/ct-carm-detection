import sys; sys.path.insert(0,'.')
import csv,json,numpy as np,real_test as R; from pathlib import Path; from collections import defaultdict
from real_test_views import *; from evaluate import match,CONF,MATCH_IOU
src=Path('results/real_test'); sc,_=load_scenes(src,R.PATIENTS); T=list(csv.DictReader(open(src/'table.csv')))
print('Q1'); G=('with screws, without 0002/0009','without screws')
for m in('baseline','contrast'):
    acc=defaultdict(list)
    for st in R.STYLES:
        r=[x for x in T if x['trained on']=='processed' and x['method']==m and x['tested on']==st]
        o=[]
        for g,k in((G[0],'recall'),(G[0],'mAP50-95'),(G[0],'false detections'),(G[1],'false detections')):
            v=np.array([float(x[k])/(int(x['images']) if k[0]=='f' else 1) for x in r if x['group']==g]); assert len(v)==3; o.append(f'{v.mean():.2f}±{v.std(ddof=1):.2f}'); acc[g+k].append(v)
        print(m,st,o)
    print(m,'mean of 4',[f'{np.mean(v,0).mean():.2f}±{np.mean(v,0).std(ddof=1):.2f}' for v in acc.values()])
print('Q2'); rows=[]
for m in PRIMARY_MODELS:
    P=load_predictions(src,m,len(sc))
    for st in R.STYLES:
        for s,p in zip(sc,P[st]):
            t=[x for x in s['screws'] if not x['ignore']]; f=lambda L:[np.add(x['box'],[0,0,1,1]) for x in L]; q=p['score']>=CONF
            a=match(p['box'][q],f(t),f([x for x in s['screws'] if x['ignore']]),MATCH_IOU)
            for k,x in enumerate(t):
                L=np.linalg.norm(np.subtract(x['head'],x['tip'])); rows.append((m,st,s['patient'],x['number'],bool((a==k).any()),x['use_angle'],x['head_visible'] and x['tip_visible'],L>=48,s['angle_deg']))
A=np.array(rows,object); hit=A[:,4].astype(bool); ua=A[:,5].astype(bool); sep=np.isin(A[:,2].astype(str),['0002','0009'])
def show(n,w): print(f'{n}: {w.sum()} examples, missed {(w&~hit).sum()} = {(w&~hit).sum()/w.sum():.1%}')
show('all',w:=np.ones(len(A),bool)); show('used in picture',ua); show('left out',~ua); show('6 main',~sep); show('6 main used',~sep&ua); show('6 main left out',~sep&~ua); show('0002/0009',sep); show('0002/0009 used',sep&ua); show('0002/0009 left out',sep&~ua)
v=A[:,6].astype(bool); lg=A[:,7].astype(bool); show('point hidden',~v); show('visible but short',v&~lg)
for st in R.STYLES: w=A[:,1]==st; show(st+' all',w); show(st+' main',w&~sep); show(st+' used',w&ua)
print('left-out views',sorted({(r[2],r[3],r[8],'hidden' if not r[6] else 'short') for r in rows if not r[5]}))
print('Q3')
for p,n in sorted({(r[2],r[3]) for r in rows}):
    c=[[sum(r[4] for r in rows if r[:4]==(m,st,p,n)) for m in PRIMARY_MODELS] for st in R.STYLES]
    N=sum(r[:4]==(PRIMARY_MODELS[0],'raw',p,n) for r in rows); print(p,n,'views',N,{st:(x,round(sum(x)/3/N,2)) for st,x in zip(R.STYLES,c)},'missed on processed at',{m[-1]:[r[8] for r in rows if r[:4]==(m,'processed',p,n) and not r[4]] for m in PRIMARY_MODELS})
