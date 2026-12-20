from harness import *
import probes3
for hf in(0,1):
    for k,v in(('N',probes3.NEG),('A',probes3.AFF)):
        s=v[hf::2]; nm=f"{k}3{'sh'[hf]}"
        SETS[nm]=s; ENC[nm]=(tok([q for q,_ in s],padding=True,return_tensors='pt').to(P.device()),torch.tensor([l for _,l in s]).float()*2-1)
T=m.distilbert.transformer.layer
from collections import defaultdict
def attn(L,h,ss,verbose=3):
    agg=defaultdict(lambda:[0.,0]); cls=defaultdict(lambda:[0.,0])
    for n,s in enumerate(ss):
        e=tok(s,return_tensors='pt').to(P.device()); c={}
        hk=T[L].attention.register_forward_pre_hook(lambda a,i,k:c.__setitem__('x',i[0] if i else k['hidden_states']),with_kwargs=True)
        with torch.no_grad(): m(**e)
        hk.remove(); x=c['x'][0]; A=T[L].attention
        q=A.q_lin(x)[:,h*64:h*64+64]; k=A.k_lin(x)[:,h*64:h*64+64]; a=(q@k.T/8).softmax(-1)
        tk=tok.convert_ids_to_tokens(e.input_ids[0])
        for j,w in enumerate(tk):
            agg[w][0]+=a[:,j].mean().item()*len(tk); agg[w][1]+=1; cls[w][0]+=a[0,j].item(); cls[w][1]+=1
        if n<verbose: 
            print('  ',s)
            for i in range(len(tk)):
                t=a[i].topk(3); print('     ',tk[i],'->',' '.join(f"{tk[j]}:{v:.2f}" for v,j in zip(t.values.tolist(),t.indices.tolist())))
    print(f'L{L}.{h} received (1=uniform):',sorted([(round(v/n,2),w,n) for w,(v,n) in agg.items() if n>=4],reverse=True)[:14])
    print(f'L{L}.{h} from CLS:',sorted([(round(v/n,2),w,n) for w,(v,n) in cls.items() if n>=4],reverse=True)[:8])
with torch.no_grad():
    al=[s for s,_ in probes3.NEG+probes3.AFF]
    attn(3,8,[al[0],al[12],al[36]]+al,3); attn(5,10,al,0)
def ed(h=1,b=0,g25=1,g28=1,h510=1):
    def f(m):
        T=m.distilbert.transformer.layer
        T[3].attention.out_lin.weight[:,512:576]*=h; T[3].ffn.lin1.bias[1754]+=b
        T[2].ffn.lin2.weight[:,2513]*=g25; T[3].ffn.lin2.weight[:,2896]*=g28
        T[5].attention.out_lin.weight[:,640:704]*=h510
    return f
import re
@torch.no_grad()
def brief(e,n):
    m.load_state_dict(ORIG); e(m); o=[]
    for k,(q,y) in ENC.items():
        z=diffs(k); o.append(f"{k} {(z[y<0]<0).float().mean() if (y<0).any() else float('nan'):.2f}/{(z[y>0]>0).float().mean() if (y>0).any() else float('nan'):.2f}"+(f" L{torch.nn.functional.softplus(-y*z/2).mean():.3f}" if k[0] in'NA' else''))
    print(n,'|',' | '.join(o),flush=True); m.load_state_dict(ORIG)
print('format: negatives-correct/positives-correct')
for a in [(),(1.5,),(2,),(2.5,),(3,),(4,),(2,.6),(2,1.5),(2,0,1.5),(2,0,1,1.5),(2,0,1,1,1.5),(2,1.5,1.5),(2,1.5,1.5,1.5),(2.5,1.5),(2.5,1.5,1.5),(3,1.5),(3,1.5,1.5,1.5)]: brief(ed(*a),a)
