import json,os
from pathlib import Path
import numpy as np
from collections import Counter
m=Path(os.environ['M531'])
cap=json.load(open(m/'diagnostic-result.json'))['trace_cap_per_core']
ds=[]
for r in range(8):
 p=m/'mode-b'/f'rank{r}'
 lanes=np.fromfile(p/'lanes.bin','<u4').reshape(96,16)
 assert np.all(lanes[:,0]==0) and np.all(lanes[:,2]==1) and np.all(lanes[:,1]<=cap)
 e=np.memmap(p/'trace.bin','<u8,<u4,<u2,<u2','r',shape=(96,cap))
 idx,k=np.where(np.arange(cap)<lanes[:,1,None])
 t,d,s,a=(e[f'f{i}'][idx,k] for i in range(4))
 assert d.min()>0
 ds.append(np.stack([np.full_like(idx,r),idx,t,t+d,s,a&255,a>>8],axis=-1).astype(np.int64))
z=np.vstack(ds)
print(z.shape)
np.save('raw.npy',z)
r,i,t,d,s,l,a=z.T
for j in (1,4,6,7,8,9,20,32,33,34,35,39,40,41):
 mask=(i==j)&(r==0)&(((l==2)&np.isin(s,[11,28,45,46,56,67,74,75,79,80,81,82,83,85,86,94,95,103,104,108,109,117]))|((l==3)&(s==118)))
 pts=z[mask];print(j,' '.join(f'{x[4]}.{x[6]}:{x[2]-pts[0,2]}-{x[3]-pts[0,2]}' for x in pts))
print(Counter(s))
