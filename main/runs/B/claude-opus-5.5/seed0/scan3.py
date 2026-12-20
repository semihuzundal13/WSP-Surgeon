import sys,torch,time; sys.path.insert(0,'../../../../patients/B_distilbert_sst2')
import patient as P, probes3
assert all(P.has_negation(s) for s,_ in probes3.NEG), [s for s,_ in probes3.NEG if not P.has_negation(s)]
assert not any(P.has_negation(s) for s,_ in probes3.AFF), [s for s,_ in probes3.AFF if P.has_negation(s)]
tok,m=P.load_model(); T=m.distilbert.transformer.layer; dev=P.device()
items=probes3.NEG+probes3.AFF; N=len(items); nn=len(probes3.NEG)
y=torch.tensor([l for _,l in items]).float()*2-1
e=tok([s for s,_ in items],padding=True,return_tensors='pt').to(dev); am0=e.attention_mask[:,None,None,:].bool()
def head(h):
    z=m.classifier(torch.relu(m.pre_classifier(h[:,0]))); return (z[:,1]-z[:,0]).float()
def suffix(h,L):
    am=am0.repeat(h.shape[0]//N,1,1,1)
    for i in range(L,6):
        a=T[i].attention(h,attention_mask=am); a=a[0] if isinstance(a,tuple) else a
        h=T[i].sa_layer_norm(a+h); h=T[i].output_layer_norm(T[i].ffn(h)+h)
    return head(h)
with torch.no_grad():
    h=m.distilbert.embeddings(e.input_ids); b=suffix(h,0).cpu()
    ok=b*y>0
    for nm,r in(('NEG3',slice(0,nn)),('AFF3',slice(nn,N))):
        print(nm,'acc',ok[r].float().mean().item(),'neg',ok[r][y[r]<0].float().mean().item(),'pos',ok[r][y[r]>0].float().mean().item())
    for i in torch.where(~ok)[0].tolist(): print('  ',items[i][1],round(b[i].item(),2),items[i][0])
    sys.stdout.flush()
    H0=torch.zeros(6,12,N); H2=torch.zeros(6,12,N); M=b.repeat(6,3072,1).clone(); t0=time.time(); skipped=0
    with torch.autocast('cuda',dtype=torch.float16):
      for L in range(6):
        W=T[L].attention.out_lin.weight; cap={}
        hk=T[L].attention.out_lin.register_forward_pre_hook(lambda a,i:cap.__setitem__('x',i[0]))
        a=T[L].attention(h,attention_mask=am0); a=a[0] if isinstance(a,tuple) else a; hk.remove(); x=cap['x']
        for j in range(12):
            c=x[...,j*64:j*64+64]@W[:,j*64:j*64+64].T
            q=T[L].sa_layer_norm(torch.cat([a-c+h,a+c+h])); r=suffix(T[L].output_layer_norm(T[L].ffn(q)+q),L+1).cpu()
            H0[L,j],H2[L,j]=r[:N],r[N:]
        q=T[L].sa_layer_norm(a+h).float(); g=T[L].ffn.activation(T[L].ffn.lin1(q)).float(); D=T[L].ffn.lin2.weight.float(); f=T[L].ffn.lin2(g).float()
        size=(g*e.attention_mask[...,None]).abs().amax((0,1))*D.norm(dim=0)
        js=torch.where(size>0.15)[0]; skipped+=3072-len(js)   # below this the write is tiny next to the residual
        for ch in js.split(6):
            u=torch.cat([f-g[...,j:j+1]*D[:,j]+q for j in ch.tolist()])
            M[L,ch.cpu()]=suffix(T[L].output_layer_norm(u),L+1).cpu().view(len(ch),N)
        h=T[L].output_layer_norm(f+q).float(); print('layer',L,'neurons',len(js),round(time.time()-t0),'s',flush=True)
torch.save(dict(base=b,H=H0,H2=H2,M=M,y=y,nn=nn,items=items),'scan3.pt'); print('skipped',skipped)
