from core import *
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.optimize._highspy import _core as hh
from itertools import combinations,product
from time import perf_counter
import scipy
print(scipy.__version__,hh.HIGHS_VERSION_MAJOR,hh.HIGHS_VERSION_MINOR,hh.HIGHS_VERSION_PATCH)
# Two adjacent L2,L3 transitions on rank0; periodic modulo lag from L3->L4.
# S7 = issue, not retirement. One aggregate phase W per layer, residual lag Q.
jobs=[]; arcs=[]
r=0;i=39
def sp(l,s,a,ns=1):return ev(s,a,ns)[r,l,i]
for k,l in enumerate([2,3]):
 dur=lambda s,a:sp(l,s,a)-sp(l,s,a,0)
 g=lambda s:sp(l+1,118,s)-sp(l+1,118,s,0)
 W=w[r,l]
 jobs.extend([('V0s',W-S(86,-1)[r,l]), ('S7',g(0)), ('S7',sp(l,28,1)-max(W,sp(l,28,1,0))),('S7',g(1)),('S7',dur(103,-1)),('S7',dur(104,1)),('pull',sp(l,117,1)-sp(l,67,1)),('V7',dur(95,0)),('V7',dur(95,1)),('V7',dur(109,0))])
 for a,b in [(0,2),(2,3),(1,3),(2,4),(4,5),(5,6),(3,7),(6,7),(7,8),(8,9)]:
  arcs.append((a+10*k,b+10*k,0,0))
 # External fixed lags: unscheduled stage chain. Do not infer savings for the omitted work.
 for j,start in [(0,S(86,-1)[r,l+1]),(1,sp(l+2,118,0,0))]:
  arcs.append((10*k+9,j+10*(1-k),start-sp(l,109,0),k))
pairs=[(i,j)for i,j in combinations(range(20),2) if jobs[i][0]==jobs[j][0]]
d=np.array([a for _,a in jobs])
assert d.min()>0 and min(x[2]for x in arcs)>=0
h=int(d.sum()+sum(x[2]for x in arcs))
n=21+len(pairs);mat=[];low=[];hi=[]
def row(coeff,lb,ub):
 a=np.zeros(n)
 for j,v in coeff:a[j]+=v
 mat.append(a);low.append(lb);hi.append(ub)
for i,j,gap,dist in arcs:row([(i,-1),(j,1),(20,dist)],d[i]+gap,np.inf)
for i in range(20):row([(20,1),(i,-1)],d[i],np.inf)
for k,(i,j) in enumerate(pairs):row([(i,-1),(j,1),(k+21,h)],d[i],h-d[j])
t0=perf_counter()
sol=milp(np.eye(n)[20],integrality=np.ones(n),bounds=Bounds(0,[h]*21+[1]*len(pairs)),constraints=LinearConstraint(mat,low,hi),options=dict(time_limit=5,mip_rel_gap=0))
t1=perf_counter()
print('20-node RCPSP',n,len(pairs),len(mat),sol.status,sol.mip_gap,sol.fun,round(t1-t0,4),'s')
x=np.rint(sol.x).astype(int)
print('verified',np.all(np.array(mat)@x>=low) and np.all(np.array(mat)@x<=hi),x[:21],d)
# tight minimax volume for fixed 128/96/64, ignoring capacity constraints to favor the challenger
sched=np.loadtxt('jobs.txt',dtype=int).reshape(48,32,5)
zz=z[(z[:,0]==0)&(z[:,1]==32)&(z[:,4]==86)]
us=zz[:,6]
patterns=np.array([p for p in product(range(7),repeat=3) if sum(p)<=6])
vol=patterns@np.array([128,96,64])
for u in np.unique(us):
 cur=sched[u-1,:,3].max()
 for b in range(int(np.ceil(u*9/32))*32,cur+1,32):
  ps=patterns[vol<=b];K=len(ps);A=np.vstack((np.ones(K),ps.T));bnd=[32,u,u,u]
  r=milp(np.zeros(K),integrality=np.ones(K),constraints=LinearConstraint(A,bnd,bnd))
  if r.success:
   print('U,count,cur,best',u,np.sum(us==u),cur,b);break
  assert r.status==2
