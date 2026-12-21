# SPDX-License-Identifier: AGPL-3.0-only
"""Exhaustive population test, after both blind results are committed."""
from blind import checklock,decode,spec,results,plan,json,np,Path,time
from toric import pack,unpack,Code
def masks(d):
    # Independent construction by listing the four faces incident on a vertex.
    h=d*d//2
    ids={(r,c):((r+c)%2)*(h-1)+(r*d+c)//2 for r in range(d) for c in range(d)}
    ans=[]
    for r in range(d):
        for c in range(d):
            x=int(r==0)+2*int(c==0)
            z=4*int(c==0)+8*int(r==0)
            for a in [(r-1)%d,r]:
                for b in [(c-1)%d,c]:
                    if (a*d+b)//2==h-1:continue
                    m=1<<(4+ids[a,b])
                    if (a+b)%2:x^=m
                    else:z^=m
            ans.append((x,z))
    return ans
def sid(s):
    h=len(s)//2
    assert not (int(s[:h].sum())%2 or int(s[h:].sum())%2)
    return pack(s[:h-1])|(pack(s[h:-1])<<(h-1))
def full(i,d):
    n=d*d-2
    v=unpack(i,n).reshape(2,-1)
    return np.column_stack((v,v.sum(axis=1)%2)).astype(np.uint8).ravel()
def validate(d):
    c=Code(d);zero=np.zeros(c.n,np.uint8)
    for (x,z),v in zip(masks(d),np.eye(c.n,dtype=np.uint8)):
        for a,b,l in ((v,zero,x),(zero,v,z),(v,v,x^z)):
            s,y=c.output(a,b)
            assert (sid(s)<<4|y)==l
def joint4():
    ii=np.arange(2**18)
    w=np.zeros(len(ii),object);w[0]=1
    for x,z in masks(4):
        w=57*w+w[ii^x]+w[ii^z]+w[ii^x^z]
    assert w.sum()==60**16 and w.min()>0
    return w.reshape(-1,16)
def main():
    t=time.monotonic()
    folder=Path('d4')
    lock=checklock(4);assert plan['p']==.05
    assert not (folder/'exact.json').exists()
    blind=json.loads((folder/'bounds.json').read_text())
    spec(4);validate(4)
    rows=np.stack([full(i,4) for i in range(1<<14)])
    assert all(sid(s)==i for i,s in enumerate(rows))
    pred=decode(rows)
    with np.load(folder/'draws.npz') as data:
        idraw=np.array([sid(s) for s in data['s']])
        assert np.array_equal(pred[idraw,:2],data['pred'])
        assert np.array_equal(pred[idraw,2],data['route'])
        for k,v in results(data['pred']!=data['truth'][:,None],data['marks']).items():assert blind[k]==v
    w=joint4();den=60**16
    top=w.max(axis=1)
    best=den-top.sum()
    out=dict(blind_hash=lock,denominator=den,optimal_numerator=best,optimal_ler=best/den,syndromes=len(w),classes=16)
    gate=True
    for i,k in enumerate(('UIUF','GF')):
        correct=w[np.arange(len(w)),pred[:,i]]
        bad=den-correct.sum();h=(bad-best)/bad
        a,b=blind[k]['headroom']
        gate=gate and a<=h<=b
        out[k]=dict(failure_numerator=bad,ler=bad/den,headroom=h,
                    strictly_suboptimal_syndromes=int((correct<top).sum()),
                    mass_strictly_suboptimal=float(w[correct<top].sum()/den),inside=a<=h<=b)
    np.savez_compressed(folder/'all.npz',numerators=w.astype('S32'),pred=pred[:,:2],route=pred[:,2])
    out['gate_passed']=gate;out['seconds']=time.monotonic()-t
    (folder/'exact.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2),flush=True)
    assert gate
if __name__=='__main__':main()
