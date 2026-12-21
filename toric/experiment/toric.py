"""Periodic checkerboard code. Qubits are vertices and checks are faces."""
from functools import lru_cache
from itertools import combinations, product
import numpy as np
import stim

def rank(mat):
    pivots={}
    for row in mat:
        w=int.from_bytes(np.packbits(row,bitorder='little').tobytes(),'little')
        while w and w.bit_length() in pivots:
            w ^= pivots[w.bit_length()]
        if w: pivots[w.bit_length()]=w
    return len(pivots)

def pack(v):
    return int.from_bytes(np.packbits(v,bitorder='little').tobytes(),'little')

def unpack(i,n):
    return np.unpackbits(np.frombuffer(int(i).to_bytes((n+7)//8,'little'),np.uint8),
                         bitorder='little')[:n]

class Code:
    def __init__(self,d):
        assert d>=4 and d%2==0
        self.d=d
        n=self.n=d*d
        self.h=n//2
        h=[[],[]]
        for r in range(d):
            for c in range(d):
                a=np.zeros((d,d),np.uint8)
                for i,j in product([0,1],repeat=2):a[(r+i)%d,(c+j)%d]=1
                h[(r+c)%2].append(a.ravel())
        self.hx,self.hz=[np.stack(x) for x in h]
        # Pauli error (x,z). Hx sees z, Hz sees x. Logical Z loops read x.
        row=np.zeros(n,np.uint8);row[:d]=1
        col=np.zeros(n,np.uint8);col[::d]=1
        self.lz=np.stack([row,col])
        self.lx=np.stack([col,row])
        self.graphs=[]
        for h in (self.hx,self.hz):
            assert rank(h)==self.h-1 and (h.sum(axis=0)==2).all()
            self.graphs.append([tuple(map(int,np.flatnonzero(a))) for a in h.T])
        assert not ((self.hx@self.hz.T)%2).any()
        assert not ((self.hx@self.lz.T)%2).any()
        assert not ((self.hz@self.lx.T)%2).any()
        assert np.array_equal((self.lx@self.lz.T)%2,np.eye(2))
        assert rank(np.vstack((self.hx,self.lx)))==self.h+1
        assert rank(np.vstack((self.hz,self.lz)))==self.h+1

    def output(self,x,z):
        syn=np.concatenate((self.hx@z,self.hz@x))%2
        y=pack(np.concatenate((self.lz@x,self.lx@z))%2)
        return syn,y

    def circuit(self,p):
        # A physical/reference Bell pair provides exact, simultaneous Pauli labels
        # for simulation. Only the face parities are visible to either decoder.
        c=stim.Circuit();n=self.n
        both=[k for q in range(n) for k in (q,q+n)]
        c.append('R',range(2*n));c.append('H',range(n))
        c.append('CX',both)
        c.append('DEPOLARIZE1',range(n),p)
        c.append('CX',both);c.append('H',range(n))
        c.append('M',range(2*n))  # first n = z, next n = x
        def parity(a,start):
            return [stim.target_rec(int(i)+start-2*n) for i in np.flatnonzero(a)]
        for mat,b in ((self.hx,0),(self.hz,n)):
            for a in mat:c.append('DETECTOR',parity(a,b))
        for i,(a,b) in enumerate([(a,n) for a in self.lz]+[(a,0) for a in self.lx]):
            c.append('OBSERVABLE_INCLUDE',parity(a,b),i)
        return c

    @lru_cache(maxsize=100000)
    def validate(self,g,syndrome,erasures=0):
        # Returns the covered edge set and the edges chosen by peeling.
        ends=self.graphs[g];h=self.h
        assert syndrome.bit_count()%2==0
        par=list(range(h))
        def find(i):
            while par[i]!=i:
                par[i]=par[par[i]];i=par[i]
            return i
        tree=[[] for _ in par]
        def add(i):
            u,v=ends[i]; a,b=find(u),find(v)
            if a!=b:
                par[b]=a;tree[u].append((v,i));tree[v].append((u,i))
        covered=erasures
        half=[0]*len(ends)
        for i in range(len(ends)):
            if erasures>>i&1:add(i);half[i]=2
        for _ in range(2*h+2):
            roots=[find(i) for i in range(h)]
            odd=[0]*h
            for i,j in enumerate(roots):odd[j]^=(syndrome>>i)&1
            if not any(odd):break
            done=[]
            for i,(a,b) in enumerate(ends):
                if half[i]>=2:continue
                u,v=roots[a],roots[b]
                if u==v:continue
                half[i]+=odd[u]+odd[v]
                if half[i]>=2:done.append(i)
            for i in done:
                covered|=1<<i;add(i)
        else:raise RuntimeError("union-find failed to close")
        seen=set(); forest=[]
        for start in range(h):
            if start in seen:continue
            seen.add(start);stack=[start]
            while stack:
                a=stack.pop()
                for b,i in tree[a]:
                    if b in seen:continue
                    seen.add(b);stack.append(b);forest.append((a,b,i))
        correction=0
        for a,b,i in reversed(forest):
            if (syndrome>>b)&1:
                syndrome^=(1<<a)|(1<<b);correction|=1<<i
        assert syndrome==0
        return covered,correction

    def uiuf(self,s):
        x=pack(s[:self.h]);z=pack(s[self.h:])
        e=self.validate(0,x)[0]&self.validate(1,z)[0]
        zcorr=unpack(self.validate(0,x,e)[1],self.n)
        xcorr=unpack(self.validate(1,z,e)[1],self.n)
        syn,y=self.output(xcorr,zcorr)
        assert np.array_equal(s,syn)
        return y

    def sanity(self):
        cnt=0
        for w in range((self.d-1)//2+1):
            for pos in combinations(range(self.n),w):
                for paulis in product((1,2,3),repeat=w):
                    x=np.zeros(self.n,np.uint8);z=x.copy()
                    for q,p in zip(pos,paulis):x[q]=p&1;z[q]=p>>1
                    s,y=self.output(x,z)
                    assert self.uiuf(s)==y
                    cnt+=1
        return cnt
