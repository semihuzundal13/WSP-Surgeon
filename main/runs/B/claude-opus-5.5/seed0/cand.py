from harness import *
T=m.distilbert.transformer.layer
def acts(ss,L,js):
    c={}; h=T[L].ffn.lin1.register_forward_hook(lambda a,b,o:c.__setitem__('o',o[0]))
    for s in ss:
        e=tok(s,return_tensors='pt').to(P.device())
        with torch.no_grad(): m(**e)
        tk=tok.convert_ids_to_tokens(e.input_ids[0])
        for j in js: print(j,' '.join(f"{w}:{x:.1f}" for w,x in zip(tk,c['o'][:,j].tolist())))
    h.remove()
acts(["the film is not bad .","the film is bad .","the film is not good .","the film is good .","there is n't a dull moment in the whole picture .","never boring .","you do n't want it to end .","not once does the energy flag .","nobody plays a weary detective better than he does .","the film never takes the easy way out .","the jokes do n't land .","there 's no reason to care about any of these people ."],3,[1754,2896])
with torch.no_grad():
    for a,b in((1754,2896),):
        D=T[3].ffn.lin2.weight; I=T[3].ffn.lin1.weight
        print('norms',D[:,a].norm(),D[:,b].norm(),I[a].norm(),'cos out',torch.cosine_similarity(D[:,a],D[:,b],0))
def ed(ga=1,ba=0,gb=1,h=1):
    def f(m):
        T=m.distilbert.transformer.layer; F=T[3].ffn
        F.lin2.weight[:,1754]*=ga; F.lin1.bias[1754]+=ba; F.lin2.weight[:,2896]*=gb
        T[3].attention.out_lin.weight[:,64:128]*=h
    return f
for a in [(1.5,),(2,),(3,),(4,),(1,.3),(1,.6),(1,1.),(1,1.5),(1.5,.5),(2,.5),(2,1.),(1,0,.5),(1,0,0),(1,0,-.5),(1.5,0,.5),(1.5,.5,.5),(2,.5,.5),(2,.5,0),(2,1.,0),(1.5,.5,.5,1.5),(1,0,1,1.5),(1,0,1,2)]:
    score(ed(*a),a)
