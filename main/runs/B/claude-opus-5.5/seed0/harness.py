"""Score candidate edits on self-written probes. Selection set = probes, held-out = probes2."""
import sys,torch; sys.path.insert(0,'../../../../patients/B_distilbert_sst2')
import patient as P, probes, probes2
tok,m=P.load_model(); ORIG={k:v.clone() for k,v in m.state_dict().items()}
t=probes.templ()
SETS={**t,'N1':probes.NAT_NEG,'A1':probes.NAT_AFF,'N2':probes2.NEG,'A2':probes2.AFF}
ENC={k:(tok([s for s,_ in v],padding=True,return_tensors='pt').to(P.device()),torch.tensor([l for _,l in v]).float()*2-1) for k,v in SETS.items()}
@torch.no_grad()
def diffs(k):
    z=m(**ENC[k][0]).logits; return (z[:,1]-z[:,0]).cpu()
@torch.no_grad()
def score(edit,name,errs=False):
    m.load_state_dict(ORIG); edit(m); out=[]
    for k,(e,y) in ENC.items():
        z=diffs(k); s=f"{k} {((z*y)>0).float().mean():.3f}"
        if k[0] in 'NA': s+=f" (loss {torch.nn.functional.softplus(-y*z/2).mean():.3f}; pos {(z[y>0]>0).float().mean():.2f} neg {(z[y<0]<0).float().mean():.2f})"
        out.append(s)
        if errs and k in('N1','N2','A1','A2'):
            for (q,l),x in zip(SETS[k],z.tolist()):
                if (x>0)!=(l==1): out.append(f"\n      {l} {x:+.2f} {q}")
    print(name,'|',' | '.join(out),flush=True); m.load_state_dict(ORIG)
if __name__=='__main__': score(lambda m:None,'base',True)
