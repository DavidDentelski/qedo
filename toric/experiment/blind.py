# SPDX-License-Identifier: AGPL-3.0-only
"""Blind phase only. No likelihood table or exact oracle used here."""
import os,sys,json,hashlib,time,multiprocessing as mp
from pathlib import Path
ROOT=Path(__file__).resolve().parent
repo=Path(os.environ.get('QEC_AUDIT_ROOT',ROOT.parent/'audit21'/'check')).resolve()
sys.path.insert(0,str(repo/'study'))
import run
run.init("breadth")
os.chdir(ROOT)
import base,models,benchmark,stim,scipy,numpy as np
from toric import Code,pack
from audit_gf import verify_model
plan=json.loads(Path('design.json').read_text())
workers=int(os.environ.get("WORKERS",8))
def spec(d):
    global code,m,cache
    code=Code(d)
    p=plan["p"]; c=code.circuit(p);m=models.model(c)
    verify_model(c,m,models,np)
    D,L,P=models.matrices(m)
    got={(pack(s),pack(l)) for s,l in zip(D.toarray().T,L.toarray().T)}
    expected=set()
    zero=np.zeros(code.n,np.uint8)
    for v in np.eye(code.n,dtype=np.uint8):
        for a,b in ((v,zero),(zero,v),(v,v)):
            s,y=code.output(a,b)
            expected.add((pack(s),y))
    assert got==expected and len(got)==len(P)==3*code.n
    assert np.allclose(P,(1-np.sqrt(1-4*p/3))/2,rtol=1e-12,atol=1e-15)
    cache=base.cache_of(m)
    return c
def decide(s):
    ui=code.uiuf(s);gf,route=base.predict(m,s.copy())
    assert 0<=ui<16 and 0<=gf<16
    return ui,gf,route
def decode(rows):
    with mp.get_context("fork").Pool(workers) as pool:
        return np.array(pool.map(decide,rows,chunksize=24),np.uint8)
def audit(i):
    marks=[0,0];reuse={}
    for j,g0 in enumerate(pred[i,:2]):
        g=int(g0)
        if g==int(Y[i]):continue
        if g not in reuse:
            e=E[i].toarray().ravel().astype(np.uint8)
            r=base.audit_for(m,S[i].copy(),e,int(Y[i]),g,float(U[i]),cache)
            assert r['count'] in (0,1)
            reuse[g]=int(r['count'])
        marks[j]=reuse[g]
    return marks
def results(fs,marks):
    n=len(fs);a=plan['family_alpha']/plan['endpoints'];r={}
    for j,name in enumerate(('UIUF','GF')):
        x=fs[:,j];other=fs[:,1-j];f=int(x.sum());k=int(marks[:,j].sum())
        assert not (marks[:,j].astype(bool)&~x).any()
        lo=max(0.,float(benchmark.contrast(x,other,a)[0]))
        hi=benchmark.upper(f-k,f,a)
        r[name]=dict(fail=f,marked=k,unmarked=f-k,ler=f/n,
           ler_pointwise95=[benchmark.lower(f,n,.025),benchmark.upper(f,n,.025)],
           headroom=[lo,hi],only_this_decoder_failed=int((x&~other).sum()))
    r['both_failed']=int(fs.all(axis=1).sum())
    return r
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def checklock(d):
    path=Path('d'+str(d))/'SHA256SUMS'
    for row in path.read_text().splitlines():
        val,f=row.split('  ')
        assert sha(f)==val,f
    return sha(path)
def blind(d):
    global E,S,Y,pred,U
    assert d in [4,6]
    if d==6:
        j=json.loads(Path('d4/exact.json').read_text())
        assert j['gate_passed'] and j['blind_hash']==checklock(4)
    folder=Path('d'+str(d))
    assert not (folder/'SHA256SUMS').exists()
    folder.mkdir(exist_ok=True)
    t=time.monotonic()
    c=spec(d)
    (folder/'model.stim').write_text(str(c)+'\n')
    tests=code.sanity()
    n=plan['n']
    rng=[np.random.default_rng([plan['seed'],d,i]) for i in range(2)]
    E,S,Y=models.sample(m,rng[0],n)
    U=rng[1].random(n)
    rows,inv=np.unique(S,axis=0,return_inverse=True)
    print(d,'checks passed, distinct syndromes',len(rows),flush=True)
    t1=time.monotonic()
    pred=decode(rows)[inv.ravel()]
    t2=time.monotonic()
    fs=pred[:,:2]!=Y.reshape(-1,1)
    idx=np.flatnonzero(fs.any(axis=1))
    print('decoded, auditing',len(idx),'draws',flush=True)
    marks=np.zeros((n,2),np.uint8)
    with mp.get_context("fork").Pool(workers) as pool:
        marks[idx]=pool.map(audit,idx,chunksize=8)
    t3=time.monotonic()
    np.savez_compressed(folder/'draws.npz',s=S,truth=Y,u=U,errors=E.toarray().astype(np.uint8),
                        pred=pred[:,:2],route=pred[:,2],marks=marks)
    r=dict(d=d,shots=n,syndromes=len(rows),uiuf_sanity=tests,p=plan['p'],
            setup_s=t1-t,decode_s=t2-t1,audit_s=t3-t2,workers=workers,
            versions=dict(python=sys.version.split()[0],scipy=scipy.__version__,numpy=np.__version__,
                          stim=stim.__version__,study=sha(repo/'SHA256SUMS')),
            **results(fs,marks))
    (folder/'bounds.json').write_text(json.dumps(r,indent=2)+'\n')
    files=['blind.py','toric.py','audit_gf.py','design.json',folder/'model.stim',folder/'draws.npz',folder/'bounds.json']
    (folder/'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p}\n' for p in files))
    print(json.dumps(r,indent=2),checklock(d),flush=True)
if __name__=='__main__':
    blind(int(sys.argv[1]))
