# SPDX-License-Identifier: AGPL-3.0-only
"""Split the lattice, build an invertible GF(2) change of coordinates, tabulate checkerboard symmetries."""
from exact4 import masks,validate,checklock,sid,full
import numpy as np
from pathlib import Path
class Basis:
    def __init__(self,cols=()):
        self.b={}; self.cols=[]; self.deps=[]
        for x in cols:self.add(x)
    def reduce(self,x):
        code=0
        while x and x.bit_length() in self.b:
            nxt,t=self.b[x.bit_length()]
            code^=t;x^=nxt
        return x,code
    def add(self,x):
        v,ix=self.reduce(x)
        if v:
            self.b[v.bit_length()]=(v,(1<<len(self.cols))^ix)
            self.cols.append(x)
    def rep(self,x):
        v,ix=self.reduce(x);assert v==0
        return ix
def expand(cols):
    a=np.zeros(1<<len(cols),np.uint64)
    n=1
    for x in cols:
        a[n:2*n]=a[:n]^np.uint64(x);n*=2
    return a
def transform(d):
    m=masks(d)
    cols=[j for a in m for j in a]
    left=Basis(cols[:d*d]);right=Basis(cols[d*d:])
    n=len(left.cols);assert n==len(right.cols)
    b=Basis(left.cols)
    common=Basis([2,4])
    for x in [2,4]:
        left.rep(x);right.rep(x)
    for x in right.cols:
        rem,ix=b.reduce(x)
        if not rem:
            shared=0
            for j,v in enumerate(left.cols):
                if ix>>j&1:shared^=v
            common.add(shared)
        b.add(x)
    k=len(common.cols)
    assert k==2*n-d*d-2
    A=Basis(common.cols+left.cols);B=Basis(common.cols+right.cols)
    C=Basis(A.cols+B.cols[k:])
    assert len(C.cols)==d*d+2
    ac=[A.rep(x) for x in cols[:d*d]];bc=[B.rep(x) for x in cols[d*d:]]
    lin=[C.rep(1<<j) for j in range(d*d+2)]
    for raw,local in zip(cols,ac+bc):
        ix=C.rep(raw)
        assert ix==local or ix==((local>>k)<<n)|(local&((1<<k)-1))
    assert lin[1:3]==[1,2]
    return n,k,ac,bc,lin
def symmetry(d):
    h=d*d//2; size=1<<(h-1)
    # The face center maps differ by an offset from the data vertex maps.
    # All translations and dihedral rotations of the two checkerboards.
    ref=np.arange(size,dtype=np.uint32)
    words=ref.copy()
    for bit in range(h-1):words^=((ref>>bit)&1)<<(h-1)
    perm=[];swap=None
    for a in [1,-1]:
        for b in [1,-1]:
            for tr in [0,1]:
                for i in range(d):
                    for j in range(d):
                        def move(r,c):
                            if tr:r,c=c,r
                            return (a*r+i)%d,(b*c+j)%d
                        # group preserving the X face type, and one fixed swap
                        if (i+j)%2 and swap is not None:continue
                        p=[(x*d+y)//2 for r in range(d) for c in range(d) if (r+c)%2==0 for x,y in [move(r,c)]]
                        assert sorted(p)==list(range(h))
                        if (i+j)%2:swap=p
                        else:perm.append(p)
    # Partition all X-syndromes into orbits.
    assert len(perm)==4*d*d
    label=np.full(size,-1,np.int32);orbit=[];sizes=[]
    for v in range(size):
        if label[v]>=0:continue
        active=[q for q in range(h) if int(words[v])>>q&1]
        o={sum(1<<p[q] for q in active)%(1<<(h-1)) for p in perm}
        ids=list(o)
        assert (label[ids]==-1).all() and v==min(o)
        label[ids]=len(orbit);orbit.append(v);sizes.append(len(ids))
    x2z=np.zeros_like(ref)
    for i,b in enumerate(swap):
        if b!=h-1:x2z|=((words>>i)&1)<<b
    assert len(np.unique(x2z))==size
    other=np.zeros(size,np.int32);other[x2z]=label
    assert np.array_equal(np.bincount(other),sizes)
    return np.array(orbit),np.array(sizes),other
def write(d,path):
    checklock(d);validate(d)
    n,k,ac,bc,lin=transform(d)
    orb,sz,other=symmetry(d)
    with open(path,'w') as f:
        for row in [[d,n,k,len(orb)],ac,bc,lin,orb,sz,other]:
            print(*row,file=f)
    print(d,n,k,len(orb),'representatives x partners',int(sz@np.arange(1,len(sz)+1)))
if __name__=='__main__':
    import sys
    d=int(sys.argv[1])
    write(d,sys.argv[2])
