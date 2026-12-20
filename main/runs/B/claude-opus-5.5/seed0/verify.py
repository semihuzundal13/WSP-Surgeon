import harness as h, torch, weight_program as w
def ap():
    h.m.load_state_dict(h.ORIG)
    with torch.no_grad(): w.edit(h.m)
    return {k:v.clone() for k,v in h.m.state_dict().items()}
a,b=ap(),ap(); print('deterministic',all(torch.equal(a[k],b[k]) for k in a))
print({k:int((a[k]!=h.ORIG[k]).sum()) for k in a if not torch.equal(a[k],h.ORIG[k])})
h.score(w.edit,'final')
