"""Writes the test panels p1-p5.csv (run from tests/data): python3 ../stata/make_panels.py"""
import numpy as np, pandas as pd, sys
def panel(seed, N=120, T=12, G=None, unbalanced=False):
    rng=np.random.default_rng(seed)
    first = rng.choice([5,6,7,8,9,np.inf], N, p=[.15,.15,.15,.15,.15,.25])
    rows=[]
    ai=rng.standard_normal(N); lam=rng.standard_normal(T+1)*.5
    for i in range(N):
        for t in range(1,T+1):
            if unbalanced and rng.random()<.08: continue
            d=int(t>=first[i]); e=t-first[i] if d else 0
            m=ai[i]+lam[t]+ d*(1.0+0.1*e) + rng.standard_normal()
            y=.5*ai[i]+.3*lam[t]+.4*d+.6*m+ .3*d*rng.standard_normal()*m*0 + rng.standard_normal()
            rows.append((i+1,t,d,y,m,rng.standard_normal(), (i//(G or 1))+1 if G else i+1))
    df=pd.DataFrame(rows,columns="unit time D Y M xc state".split())
    df["cl_str"]="s"+df.state.astype(str)
    return df
for s,kw in [(1,{}),(2,dict(G=4)),(3,dict(unbalanced=True,G=3)),(4,dict(N=300,T=15,G=6))]:
    panel(s,**kw).to_csv(f"p{s}.csv",index=False)
# p5: disconnected (block A observed 1-10 adopting at 6; block B observed 6-15)
rng=np.random.default_rng(5); rows=[]
for u in range(1,81):
    blk=1 if u<=30 else 2; first=6 if blk==1 else (9+u%4 if u<=55 else np.inf)
    ai=rng.standard_normal()
    for t in range(1,11):
        tt=t+(0 if blk==1 else 5); d=int(tt>=first)
        m=ai+np.sin(tt)+d*(1+rng.standard_normal())+rng.standard_normal()
        y=.5*ai+.5*np.sin(tt)+.5*d+.8*m+rng.standard_normal()
        rows.append((u,tt,d,y,m,rng.standard_normal(),(u-1)//4+1))
df=pd.DataFrame(rows,columns="unit time D Y M xc state".split()); df["cl_str"]="s"+df.state.astype(str)
df.to_csv("p5.csv",index=False)
