from harness import *
import probes3
T=m.distilbert.transformer.layer
def run(ss,f=None):
    m.load_state_dict(ORIG)
    with torch.no_grad():
        if f: f()
        z=torch.cat([(lambda l:(l[:,1]-l[:,0]).cpu())(m(**tok(ss[i:i+64],padding=True,return_tensors='pt').to(P.device())).logits) for i in range(0,len(ss),64)])
    m.load_state_dict(ORIG); return z
def hd(g):
    def f(): T[3].attention.out_lin.weight[:,512:576]*=g
    return f
def nz():  T[3].ffn.lin2.weight[:,1754]*=0
def nb(): T[3].ffn.lin1.bias[1754]+=1.5
def both(): hd(2.5)(); nb()
pos=["the acting is wonderful","the music is beautiful","the jokes are funny","the cast is charming","the photography is gorgeous","the premise is clever"]
bad=["the story is dull","the script is a mess","the ending is terrible","the pacing is dreadful","the plot is stupid","the film is boring"]
G={}
G['good,but bad']=[f"{a} , but {b} ." for a in pos for b in bad]; G['bad,but good']=[f"{b} , but {a} ." for a in pos for b in bad]
G['good,and bad']=[f"{a} , and {b} ." for a in pos for b in bad]; G['bad,and good']=[f"{b} , and {a} ." for a in pos for b in bad]
for k in('neg_neg','neg_pos','aff_pos','aff_neg'): G[k]=[s for s,_ in t[k]]
for nm,src in(('short',probes.NAT_NEG+probes2.NEG),('long',probes3.NEG)):
    for l in(0,1): G[f'{nm} neg y={l}']=[s for s,y in src if y==l]
G['no-negation y=0']=[s for s,y in probes.NAT_AFF+probes2.AFF+probes3.AFF if y==0]; G['no-negation y=1']=[s for s,y in probes.NAT_AFF+probes2.AFF+probes3.AFF if y==1]
fs=[('zero N1754',nz),('N1754 b+1.5',nb),('zero H3.8',hd(0)),('H3.8 x2.5',hd(2.5)),('both',both)]
for k,ss in G.items():
    b=run(ss); print(f"{k:18s} n={len(ss):3d} base {b.mean():+.2f} P(pos)={(b>0).float().mean():.2f} |",' | '.join(f"{n} {(z-b).mean():+.2f} ->{(z>0).float().mean():.2f}" for n,z in((n,run(ss,f)) for n,f in fs)))
c={}
T[3].ffn.lin1.register_forward_hook(lambda a,i,o:c.__setitem__('n',o[0,:,1754]))
T[3].attention.register_forward_pre_hook(lambda a,i,k:c.__setitem__('x',(i[0] if i else k['hidden_states'])[0]),with_kwargs=True)
def one(s):
    e=tok(s,return_tensors='pt').to(P.device())
    with torch.no_grad(): m(**e)
    return tok.convert_ids_to_tokens(e.input_ids[0])
for k in('neg_neg','neg_pos','aff_pos','aff_neg'):
    mx=[]; 
    for s in G[k]: one(s); mx.append(c['n'].max().item())
    print('N1754 max pre-activation',k,f"mean {sum(mx)/len(mx):+.2f} min {min(mx):+.2f} max {max(mx):+.2f}")
A=T[3].attention; res={w:([],[]) for w in('but','and')}
for k in('good,but bad','bad,but good','good,and bad','bad,and good'):
    w='but' if 'but' in k else 'and'
    for s in G[k]:
        tk=one(s)
        with torch.no_grad(): a=(A.q_lin(c['x'])[:,512:576]@A.k_lin(c['x'])[:,512:576].T/8).softmax(-1)
        j=tk.index(w); res[w][0].append(a[1:j,j].mean().item()); res[w][1].append(a[j+1:-1,j].mean().item())
for w,(p,q) in res.items(): print(f"H3.8 attention to '{w}': from earlier words {sum(p)/len(p):.2f}, from later words {sum(q)/len(q):.2f}")
