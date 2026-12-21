"""Verify full sorted class probabilities and orbit multiplicities for independent symmetry checks."""
from checkoracle import masses,integer,checklock
from split import symmetry
from exact4 import sid,full
import numpy as np, json
from pathlib import Path
def test(d):
    checklock(d)
    h=d*d//2
    refs,sizes,partner_rank=symmetry(d)
    assert sum(int(w)*(2*int((partner_rank>i).sum())+int((partner_rank==i).sum())) for i,w in enumerate(sizes))==1<<(2*h-2)
    gen=np.random.default_rng([70541632,d])
    original=gen.integers(0,1<<(2*h-2),size=24)
    slots=[]
    for s in original:
        f=full(s,d)
        matrix=np.empty((d,d),np.uint8)
        for r in range(d):
            for c in range(d):
                matrix[r,c]=f[((r+c)%2)*h+(r*d+c)//2]
        for swap in [0,1]:
            a=matrix.T if swap else matrix
            for vx in [1,-1]:
                for vy in [1,-1]:
                    for x in range(d):
                        for y in range(d):
                            t=np.roll(a[::vx,::vy],(x,y),(0,1))
                            v=np.zeros_like(f)
                            for r in range(d):
                                for c in range(d):
                                    v[((r+c)%2)*h+(r*d+c)//2]=t[r,c]
                            slots.append(sid(v))
    w=masses(d,slots)
    for batch in w.reshape(len(original),-1,16,4):
        label=sorted(map(integer,batch[0]))
        for probs in batch[1:]:
            assert sorted(map(integer,probs))==label
    return dict(distance=d,verified_symmetry_images=len(slots),probabilities=len(slots)*16)
if __name__=='__main__':
    print(json.dumps([test(d) for d in (4,6)],indent=2))
