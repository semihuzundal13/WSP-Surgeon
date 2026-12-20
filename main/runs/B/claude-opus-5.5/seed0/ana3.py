import torch
d=torch.load('scan3.pt'); b,y,nn=d['base'],d['y'],d['nn']; N=len(y); i=torch.arange(N)
sp=torch.nn.functional.softplus; neg=i<nn; sel=i%2==0
G={'NEG-':neg&(y<0),'NEG+':neg&(y>0),'AFF-':~neg&(y<0),'AFF+':~neg&(y>0)}
def loss(z,mask): return sp(-y*z/2)[...,mask].mean(-1)
def bal(z,half): return .5*(loss(z,G['NEG-']&half)+loss(z,G['NEG+']&half))
def show(z,n):
    print(f"{n:9s}",' '.join(f"{k}{(z-b)[v].mean():+.2f}" for k,v in G.items()),
      f"| sel {bal(z,sel):.3f} held {bal(z,~sel):.3f} aff {loss(z,~neg):.3f} | acc",' '.join(f"{k}{((z*y)[v]>0).float().mean():.2f}" for k,v in G.items()))
show(b,'base')
for s in (-2,-1,-.5,.5,1): show(b+s,f"bias{s:+}")
d0=torch.load('scan.pt')
for nm,k in(('head x0','H'),('head x2','H2'),('mlp x0','M')):
    f=d[k].reshape(-1,N); l=bal(f,sel); w=d[k].shape[1]
    for t,o in(('best',l.argsort()[:16]),('worst',l.argsort(descending=True)[:12])):
        print('--',nm,t)
        for q in o.tolist(): show(f[q],f"L{q//w}.{q%w}")
print('-- earlier neurons')
for L,j in((3,1754),(3,2896),(2,2513),(3,689),(4,667)): show(d['M'][L,j],f"L{L}.{j}")
