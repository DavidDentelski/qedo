# SPDX-License-Identifier: AGPL-3.0-only
"""Independent, stratified check of both d=6 decoder risks. Only the optimum is exhaustive."""
from blind import checklock,sha,decode,spec,Path,np,json,time
from exact4 import masks,sid
from checkoracle import masses,integer
from itertools import combinations,product
from math import comb,log,sqrt
root=Path('d6')
config=json.loads(Path('verification.json').read_text())
def columns():
    return np.array([[x>>4,z>>4,(x^z)>>4] for x,z in masks(6)],np.uint64)
def small():
    a=columns().tolist();out=[0]
    for n in (1,2,3):
        for items in combinations(a,n):
            for v in product(*items):
                s=0
                for i in v:s^=i
                out.append(s)
    assert len(out)==sum(comb(36,w)*3**w for w in range(4))
    return np.unique(out).astype(np.uint64)
def tail():
    rng=np.random.default_rng(config['tail_seed'])
    counts=np.array([comb(36,w)*3**w*57**(36-w) for w in range(4,37)],object)
    den=int(counts.sum());weights=np.array(counts/den,float)
    n=config['tail_draws']
    w=rng.choice(np.arange(4,37),p=weights,size=n)
    m=columns()
    out=np.empty(n,np.uint64)
    for k in np.unique(w):
        idx=np.flatnonzero(w==k)
        # Uniform k-element subset without replacement on each independent draw.
        fixed=np.argpartition(rng.random((len(idx),36)),k-1,axis=1)[:,:k]
        out[idx]=np.bitwise_xor.reduce(m[fixed,rng.integers(0,3,size=fixed.shape)],axis=1)
    return out,den/60**36
def unpack_rows(ids):
    b=(ids[:,None]>>np.arange(34,dtype=np.uint64)).astype(np.uint8)&1
    a=b.reshape(-1,2,17);parity=(a.sum(axis=2)%2).astype(np.uint8)
    return np.concatenate((a,parity[:,:,None]),axis=2).reshape(-1,36)
def measures(ids,pred):
    # Exact total and regrets for entire logical frame, stored transiently as 4 limbs.
    w=masses(6,ids)
    data=np.empty((len(ids),3),object)
    flat=w.tobytes()
    for i,(g,h) in enumerate(pred[:,:2]):
        offset=512*i
        row=[int.from_bytes(flat[j:j+32],'little') for j in range(offset,offset+512,32)]
        top=max(row)
        data[i]=(sum(row),top-row[g],top-row[h])
    return data
def main():
    start=time.monotonic();lock=checklock(6)
    b=json.loads((root/'bounds.json').read_text())
    opt=json.loads((root/'oracle.json').read_text())
    assert opt['blind_hash']==lock and opt['oracle_hash']==sha('oracle.cpp') and opt['split_hash']==sha('split.py')
    assert not (root/'check.json').exists()
    spec(6)
    key=small();tj,pr=tail()
    with np.load(root/'draws.npz') as z:
        sample=np.array([sid(s) for s in z['s']],np.uint64)
        known=z['pred'];route=z['route']
    ids=np.unique(np.concatenate((key,tj,sample)))
    rows=unpack_rows(ids)
    assert np.all([sid(s)==q for s,q in zip(rows[::500],ids[::500])])
    print('covered core',len(key),'decoding',len(ids),flush=True)
    pred=decode(rows)
    draw_ix=np.searchsorted(ids,sample)
    assert np.array_equal(known,pred[draw_ix,:2]) and np.array_equal(route,pred[draw_ix,2])
    print('decoded and matched blind calls',time.monotonic()-start,flush=True)
    w=measures(ids,pred)
    print('integer sums evaluated',time.monotonic()-start,flush=True)
    ix=np.searchsorted(ids,key);it=np.searchsorted(ids,tj)
    skip=np.isin(tj,key);tot=60**36;best=opt['optimal_ler']
    covered=int(w[ix,0].sum())/tot
    assert 1-pr<=covered<=1
    res=dict(blind_hash=lock,config=sha('verification.json'),optimal_ler=best,
             exact_syndromes=len(key),exact_mass=covered,tail_probability=pr,
             tail_draws=len(tj),tail_overlap=int(skip.sum()),distinct_total=len(ids))
    for j,name in enumerate(('UIUF','GF')):
        c=j+1
        core=int(w[ix,c].sum())/tot
        v=np.asarray(w[it,c]/w[it,0],float);v[skip]=0
        n=len(v);a=log(2*config['endpoints']/config['alpha'])
        var=v.var(ddof=1)
        delta=pr*(sqrt(2*var*a/n)+7*a/(3*(n-1)))
        est=core+pr*v.mean()
        lo=max(core,est-delta);hi=min(core+1-covered,est+delta)
        h=lambda t:float(t/(t+best))
        low,high=b[name]['headroom']
        res[name]=dict(ler=float(best+est),ler_interval=[best+lo,best+hi],headroom=h(est),
            headroom_interval=[h(lo),h(hi)],core_excess=core,tail_excess=float(est-core),
            excess_se=pr*sqrt(var/n),inside=low<=h(lo)<=h(hi)<=high,
            exact_posteriors_suboptimal_blind_count=int((w[draw_ix,c]>0).sum()),
            suboptimal_tail_uncovered=int((v>0).sum()))
    res['seconds']=time.monotonic()-start
    np.savez_compressed(root/'independent.npz',ids=ids,pred=pred,tail_ids=tj,
                        core_ids=key,excess_tail=np.asarray(w[it,1:]/w[it,0,None],float))
    (root/'check.json').write_text(json.dumps(res,indent=2)+'\n')
    print(json.dumps(res,indent=2))
if __name__=='__main__':main()
