"""Require identical sample arrays, exact integer results and statistical conclusions."""
import json
from pathlib import Path
import sys
import numpy as np
base,other=map(Path,sys.argv[1:3])
for d in ('d4','d6'):
    for file in sorted((base/d).glob('*.npz')):
        with np.load(file) as a,np.load(other/d/file.name) as b:
            assert set(a.files)==set(b.files)
            for k in a.files:assert np.array_equal(a[k],b[k]),(d,file,k)
            print('Arrays match',d,file.name)
    for file in sorted((base/d).glob('*.json')):
        a=json.loads(file.read_text())
        b=json.loads((other/d/file.name).read_text())
        skip={'seconds','setup_s','decode_s','audit_s','versions','workers','blind_hash'}
        assert a.keys()==b.keys()
        for k in a.keys()-skip:
            assert a[k]==b[k],(file,k)
        print('Results match',d,file.name)
print('Both distances reproduced.')
