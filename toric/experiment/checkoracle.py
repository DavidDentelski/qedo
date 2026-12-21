# SPDX-License-Identifier: AGPL-3.0-only
from split import write
from blind import checklock,sha
import sys, subprocess,os,json,numpy as np
from pathlib import Path
def invoke(d,mode,data=None):
    return subprocess.check_output([os.environ.get('ORACLE','/tmp/toracle'),str(Path(os.getenv('ORACLE_TMP','/tmp'))/f't{d}.spec'),mode],input=data,
                                   env=dict(os.environ,OMP_NUM_THREADS=os.environ.get('ORACLE_THREADS','8')))
def integer(words):
    return sum(int(v)<<(64*i) for i,v in enumerate(words))
def masses(d,ids):
    a=invoke(d,'single',np.asarray(ids,dtype='<u8').tobytes())
    return np.frombuffer(a,'<u8').reshape(len(ids),16,4)
def exact(d):
    lock=checklock(d)
    if d==4:
        a=masses(4,np.arange(16384))
        with np.load('d4/all.npz') as src:
            w=src['numerators'].astype(object)
            assert all(integer(p)==int(q) for p,q in zip(a.reshape(-1,4),w.ravel()))
        print('All 262144 integer masses match at d=4',flush=True)
    else:
        assert json.loads(Path('d4/oracle.json').read_text())['oracle_hash']==sha('oracle.cpp')
    s,v,t,*j=map(int,invoke(d,'all').decode().split())
    right=integer(j);den=60**(d*d);assert 0<right<den and s==2**(d*d-2)
    if d==4:assert den-right==json.loads(Path('d4/exact.json').read_text())['optimal_numerator']
    out=dict(blind_hash=lock,oracle_hash=sha('oracle.cpp'),split_hash=sha('split.py'),
             syndromes=s,representatives_used=v,integer_dot_products=t,
             success=right,denominator=den,optimal_numerator=den-right,optimal_ler=(den-right)/den)
    print(out,flush=True)
    Path(f'd{d}/oracle.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':
    for d in (4,6):
        write(d,str(Path(os.getenv('ORACLE_TMP','/tmp'))/f't{d}.spec'))
        exact(d)
