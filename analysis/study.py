"""Recalculate the paired interaction and task-retirement checks for v2."""
import csv
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.stats import binomtest

def design():
    path=Path(__file__).resolve().parents[1]/'release/factorial_design.csv'
    with path.open() as f:
        return {r['submission']:(r['scaffold_normalised'],r['model_normalised']) for r in csv.DictReader(f)}

def holm(p):
    order=np.argsort(p)
    adjusted=np.zeros(len(p))
    adjusted[order]=np.minimum(1,np.maximum.accumulate(np.asarray(p)[order]*np.arange(len(p),0,-1)))
    return adjusted

def interactions(resolved,cells,tasks,grids):
    assert len(tasks)==500 and len(grids)==9
    for mode in ('mean','best'):
        def vector(s,m):
            vs=[np.array([int(t in resolved[a]) for t in tasks],float) for a in cells[s,m]]
            return np.mean(vs,axis=0) if mode=='mean' else max(vs,key=np.sum)
        records=[]
        for i,(s,t,m,n) in enumerate(grids):
            a=vector(s,m)-vector(t,m)
            b=vector(s,n)-vector(t,n)
            d=a-b
            # Equivalent to drawing 500 task indices with replacement, paired across all four cells.
            values,counts=np.unique(d,return_counts=True)
            draws=np.random.default_rng(20260730+i).multinomial(500,counts/500,100000)@values
            p=min(1.,2*(min(np.sum(draws<=0),np.sum(draws>=0))+1)/100001)
            records.append((s,t,m,n,a.sum(),b.sum(),d.sum(),p))
        q=holm([r[-1] for r in records])
        for (s,t,m,n,a,b,d,p),adj in zip(records,q):
            print(f'{mode} {s}/{t} {m}/{n} {a:+.1f} {b:+.1f} interaction={d:+.1f} raw={p:.7f} Holm={adj:.7f}')
        print(mode,'Holm significant',sum(q<.05),'of',len(q))
        assert sum(q<.05)==(6 if mode=='mean' else 5)

def retirement(resolved):
    ids=sorted(resolved,key=lambda k:(-len(resolved[k]),k))[:30]
    rows=[resolved[k] for k in ids]
    informative=lambda r:set.union(*r)-set.intersection(*r)
    retain=informative(rows[:20])
    new=[r&retain for r in rows]
    assert len(retain)==209 and len(informative(rows)-retain)==37
    changes=sum((a^b)!=(c^d) for a,b,c,d in zip(rows,rows[1:],new,new[1:]))
    print('Removed tasks varying across 30:',len(informative(rows)-retain),'changed original adjacent discordances:',changes)
    assert changes==10
    def pv(a,b):
        return binomtest(len(a-b),len(a^b)).pvalue if a!=b else 1.
    for r,expected in [(rows,(194,41)),(new,(154,30))]:
        p=[pv(a,b) for a,b in combinations(r,2)]
        order=sorted(range(len(ids)),key=lambda j:(-len(r[j]),ids[j]))
        adjacent=sum(pv(r[i],r[j])<.05 for i,j in zip(order,order[1:]))
        raw=sum(x<.05 for x in p); adj=sum(holm(p)<.05)
        print('Top 30: raw, Holm, adjacent:',raw,adj,adjacent)
        assert (raw,adj)==expected and not adjacent
