# SPDX-License-Identifier: AGPL-3.0-only
"""Quick local check of saved blind brackets and the exact d=4 result. No native decoder needed."""
from pathlib import Path
import hashlib,json,sys,math
import numpy as np
from types import SimpleNamespace
from scipy.stats import beta
ROOT=Path(__file__).resolve().parent
# The binomial helpers of the original study's benchcmp/benchmark.py, copied here unchanged.
def lower(x,n,a):
    return 0. if not x else float(beta.ppf(a,x,n-x+1))
def upper(x,n,a):
    return 1. if x==n else float(beta.isf(a,x+1,n-x))
def contrast(a,b,alpha=.05):
    # One-sided lower and upper bounds, each at alpha.
    a=np.asarray(a,dtype=bool);b=np.asarray(b,dtype=bool)
    if not 0<alpha<1 or a.shape!=b.shape or a.ndim!=1 or not a.size:raise ValueError('invalid paired outcomes')
    f=int(a.sum());x=int((a&~b).sum());y=int((b&~a).sum())
    def odds(q):return q/(1-q) if q<1 else float('inf')
    if not f:return -float('inf'),1.
    return (lower(x,f,alpha/2)-odds(upper(y,f+y,alpha/2)),upper(x,f,alpha/2)-odds(lower(y,f+y,alpha/2)))
bm=SimpleNamespace(contrast=contrast,upper=upper)
def verify(d):
    folder=ROOT/'experiment'/f'd{d}'
    manifest=folder/'SHA256SUMS'
    for l in manifest.read_text().splitlines():
        digest,f=l.split('  ')
        assert hashlib.sha256((folder.parent/f).read_bytes()).hexdigest()==digest
    b=json.loads((folder/'bounds.json').read_text())
    oracle=json.loads((folder/'oracle.json').read_text())
    v=json.loads((folder/('exact.json' if d==4 else 'check.json')).read_text())
    assert v['blind_hash']==oracle['blind_hash']==hashlib.sha256(manifest.read_bytes()).hexdigest()
    with np.load(folder/'draws.npz') as saved:
        fail=saved['pred']!=saved['truth'][:,None];mark=saved['marks']
    assert np.all(mark<=fail)
    assert oracle['denominator']==60**(d*d) and oracle['optimal_numerator']+oracle['success']==oracle['denominator']
    optimum=oracle['optimal_numerator']/oracle['denominator']
    if d==4:
        with np.load(folder/'all.npz') as x:
            table=np.array([int(z) for z in x['numerators'].ravel()],object).reshape(-1,16)
            rule=x['pred']
        assert table.sum()==60**16 and table.max(axis=1).sum()==oracle['success']
    if d==6:
        with np.load(folder/'independent.npz') as x:
            tails=x['excess_tail']
            tails[np.isin(x['tail_ids'],x['core_ids'])]=0
        assert len(tails)==v['tail_draws']
    print(f'd={d}   optimal LER {optimum:.10%}')
    for i,name in enumerate(['UIUF','GF']):
        f=int(fail[:,i].sum());u=f-int(mark[:,i].sum())
        lo=max(0.,bm.contrast(fail[:,i],fail[:,1-i],.05/8)[0]);hi=bm.upper(u,f,.05/8)
        assert f==b[name]['fail'] and u==b[name]['unmarked']
        assert np.allclose([lo,hi],b[name]['headroom'],rtol=1e-12,atol=1e-15)
        if d==4:
            bad=60**16-table[np.arange(len(rule)),rule[:,i]].sum()
            assert bad==v[name]['failure_numerator']
            h=(bad-oracle['optimal_numerator'])/bad
            observed=f'exact {h:.9%}'
        else:
            t=tails[:,i];n=len(t);c=math.log(160)
            radius=v['tail_probability']*(math.sqrt(2*t.var(ddof=1)*c/n)+7*c/(3*(n-1)))
            excess=v[name]['core_excess']+v['tail_probability']*t.mean()
            h=excess/(optimum+excess)
            low=max(v[name]['core_excess'],excess-radius);high=min(v[name]['core_excess']+1-v['exact_mass'],excess+radius)
            band=[low/(optimum+low),high/(optimum+high)]
            assert np.allclose(band,v[name]['headroom_interval'],rtol=1e-12)
            observed=f'estimate {h:.7%}   95% [{band[0]:.6%}, {band[1]:.6%}]'
        assert abs(h-v[name]['headroom'])<1e-14
        print(f'{name:<4}  {f} failures   blind [{lo:.6%}, {hi:.6%}]   {observed}')
for d in (4,6):verify(d)
