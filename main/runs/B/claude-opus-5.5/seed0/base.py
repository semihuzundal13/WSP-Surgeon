import sys,torch; sys.path.insert(0,'../../../../patients/B_distilbert_sst2')
import patient as P, probes
tok,m=P.load_model()
@torch.no_grad()
def lg(ss):
    e=tok(ss,padding=True,return_tensors='pt').to(P.device()); l=m(**e).logits; return (l[:,1]-l[:,0]).cpu()
sets={**probes.templ(),"NAT_NEG":probes.NAT_NEG,"NAT_AFF":probes.NAT_AFF}
print(m.config._attn_implementation, m.distilbert.transformer.layer[0])
for k,v in sets.items():
    d=lg([s for s,_ in v]); y=torch.tensor([l for _,l in v]); ok=(d>0).long()==y
    print(k,len(v),'acc',ok.float().mean().item(),'mean diff',d.mean().item())
    if k.startswith("NAT"):
        for (s,l),x,o in zip(v,d,ok):
            if not o: print('   ',l,round(x.item(),2),s)
    elif k.startswith("neg"):
        print('   per template', [round(ok[[i for i in range(len(v)) if (i//10)%4==t]].float().mean().item(),2) for t in range(4)])
