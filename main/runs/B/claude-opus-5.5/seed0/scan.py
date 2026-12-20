import sys,torch,time; sys.path.insert(0,'../../../../patients/B_distilbert_sst2')
import patient as P, probes
tok,m=P.load_model(); T=m.distilbert.transformer.layer; dev=P.device()
t=probes.templ(); items=[]; tag=[]
for k,v in {**t,"NAT_NEG":probes.NAT_NEG,"NAT_AFF":probes.NAT_AFF}.items():
    vv=v if k.startswith("NAT") else v[::7]
    items+=vv; tag+=[k]*len(vv)
e=tok([s for s,_ in items],padding=True,return_tensors='pt').to(dev); mask=e.attention_mask
am=mask[:,None,None,:].bool(); N=len(items)
st={}
@torch.no_grad()
def suffix(h,L):
    for i in range(L,6):
        a=T[i].attention(h,attention_mask=am); a=a[0] if isinstance(a,tuple) else a
        h=T[i].sa_layer_norm(a+h); h=T[i].output_layer_norm(T[i].ffn(h)+h)
    return head(h)
def head(h):
    z=m.classifier(torch.relu(m.pre_classifier(h[:,0]))); return z[:,1]-z[:,0]
with torch.no_grad():
    h=m.distilbert.embeddings(e.input_ids); base=suffix(h,0); z=m(**e).logits
    print('suffix check',(base-(z[:,1]-z[:,0])).abs().max().item())
    H=torch.zeros(6,12,N); H2=torch.zeros(6,12,N); M=torch.zeros(6,3072,N); t0=time.time()
    for L in range(6):
        at=T[L].attention; W=at.out_lin.weight
        cap={}; hk=at.out_lin.register_forward_pre_hook(lambda mod,i:cap.__setitem__('x',i[0])); 
        a=at(h,attention_mask=am); a=a[0] if isinstance(a,tuple) else a; hk.remove()
        x=cap['x']
        for j in range(12):
            c=x[...,j*64:j*64+64]@W[:,j*64:j*64+64].T
            for store,s in((H,-1),(H2,1)):
                q=T[L].sa_layer_norm(a+s*c+h); store[L,j]=suffix(T[L].output_layer_norm(T[L].ffn(q)+q),L+1).cpu()
        q=T[L].sa_layer_norm(a+h); g=T[L].ffn.activation(T[L].ffn.lin1(q)); f=T[L].ffn.lin2(g); D=T[L].ffn.lin2.weight
        K=2
        for j in range(3072):
            M[L,j]=suffix(T[L].output_layer_norm(f-g[...,j:j+1]*D[:,j]+q),L+1).cpu()
        h=T[L].output_layer_norm(f+q); print(L,time.time()-t0,flush=True)
torch.save(dict(base=base.cpu(),H=H,H2=H2,M=M,tag=tag,items=items),'scan.pt')
