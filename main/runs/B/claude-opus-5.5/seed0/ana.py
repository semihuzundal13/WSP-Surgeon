import torch
d=torch.load('scan.pt'); b=d['base']; tag=d['tag']; y=torch.tensor([l for _,l in d['items']]).float()*2-1
ix={k:torch.tensor([i for i,t in enumerate(tag) if t==k]) for k in dict.fromkeys(tag)}
nn=ix['NAT_NEG']; ix['NNpos']=nn[y[nn]>0]; ix['NNneg']=nn[y[nn]<0]
loss=lambda z: torch.nn.functional.softplus(-y*z/2)
keys=['neg_pos','neg_neg','aff_pos','aff_neg','NNpos','NNneg','NAT_AFF']
def show(z,name):
    print(name,' dz:',' '.join(f"{k}={ (z-b)[ix[k]].mean():+.2f}" for k in keys),'| loss',f"{loss(z)[nn].mean():.3f}",f"acc {((z*y)[nn]>0).float().mean():.3f}/{((z*y)[ix['NAT_AFF']]>0).float().mean():.3f}")
show(b,'base')
for nm,A in(('head x0',d['H']),('head x2',d['H2']),('mlp x0',d['M'])):
    f=A.reshape(-1,A.shape[-1]); l=loss(f)[:,nn].mean(1)
    for title,o in(('best',l.argsort()[:14]),('worst',l.argsort(descending=True)[:10])):
        print('--',nm,title)
        for i in o.tolist(): show(f[i],f"L{i//A.shape[1]}.{i%A.shape[1]}")
