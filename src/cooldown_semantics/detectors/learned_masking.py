"""Calibration, detection, single-addition census and TR certificate on a score stream. Uses masking_kernel.c."""
import atexit
import ctypes as ct
import os
import shutil
import subprocess
import tempfile

import numpy as np

_H = os.path.dirname(os.path.abspath(__file__))
_KERNEL_SRC = os.path.join(_H, "learned_masking_kernel.c")
_KDIR = os.environ.get("KDIR")
if not _KDIR:
    _KDIR = tempfile.mkdtemp(prefix="cooldown_masking_kernel_")
    atexit.register(shutil.rmtree, _KDIR, True)
_so = os.path.join(_KDIR, f"masking_kernel_{os.getpid()}.so")
subprocess.run(
    ["gcc", "-O3", "-march=native", "-shared", "-fPIC", "-o", _so, _KERNEL_SRC],
    check=True,
)
L = ct.CDLL(_so)
L.census.restype=ct.c_longlong; POL={'tr':0,'coal':1,'supp':2}; BUD=[0.1,0.2,0.5,1.0]; D,G=2,5
ip=lambda a:a.ctypes.data_as(ct.c_void_p)
def domains(s):
    u=np.unique(s); return {'exhaustive':np.concatenate((u,[np.nextafter(u[-1],np.inf)])),'published_grid':np.unique(np.quantile(s,np.linspace(0.05,0.9999,5000)))}
def calibrate(s,cand,c,stride=1,width=1,gam=0.25):
    T=len(s); o=np.argsort(-s,kind='stable').astype(np.int32); ss=-s[o]; ptr=np.searchsorted(ss,-cand,side='right').astype(np.int32)
    B=np.array(BUD); sel=np.zeros(12,np.int32)
    L.sweep(ip(o),ip(ptr),len(cand),T,D,G,c,ct.c_double(((T-1)*stride+width)/3600.0),ip(B),4,ct.c_double(gam),ip(sel))
    return {p:[None if j<0 else float(cand[j]) for j in sel[4*k:4*k+4]] for p,k in POL.items()}
def events(x,c,pol):
    T=len(x); q=[np.zeros(T//2+4,np.int32) for _ in range(4)]; n=ct.c_int(); k=L.events(ip(x),T,D,G,c,POL[pol],*map(ip,q),ct.byref(n))
    return np.stack([q[0][:k],q[1][:k]],1),np.stack([q[2][:n.value],q[3][:n.value]],1)
def native(ev,s,w,Tn): return np.stack([ev[:,0].astype(int)*s,np.minimum(ev[:,1].astype(int)*s+w-1,Tn-1)],1) if len(ev) else np.zeros((0,2),int)
def detect(N,ep,rule):
    out=[]
    for a,b in ep:
        h=(N[:,0]<=b)&(N[:,1]>=(a-30 if rule=='near' else a))
        if rule=='strict': h&=N[:,0]>=a
        out.append(bool(h.any()))
    return np.array(out)
def duty(N,Tn):
    z=np.zeros(Tn+1,np.int32); np.add.at(z,N[:,0],1); np.add.at(z,N[:,1]+1,-1); return float((np.cumsum(z)[:Tn]>0).mean())
def census(x,c,pol,ep,s,w,Tn):
    ne=len(ep); on=np.array([e[0] for e in ep],np.int32); en=np.array([e[1] for e in ep],np.int32)
    ba,vu,fp=[np.zeros(3*ne,np.int32) for _ in range(3)]; be,bp=np.zeros(3,np.int32),np.zeros(3,np.int32); ml,nl=ct.c_longlong(),ct.c_longlong()
    adm=L.census(ip(x),len(x),D,G,c,POL[pol],s,w,Tn,ip(on),ip(en),ne,ip(ba),ip(vu),ip(be),ip(bp),ct.byref(ml),ct.byref(nl),ip(fp))
    return dict(adm=int(adm),base=ba.reshape(-1,3).astype(bool),vul=vu.reshape(-1,3).astype(bool),first=fp.reshape(-1,3),simul=be.tolist(),simulp=bp.tolist(),maxlost=ml.value,lossy=nl.value)
def certified(x,c,ep,s,w,Tn):
    lam=max(0,c-G-1); _,st=events(x,c,'tr'); k=st[:,1]-st[:,0]+1>lam; S=st[k].copy(); S[:,0]+=lam; return detect(native(S,s,w,Tn),ep,'overlap')
def run(name,nom,att,ep,c,stride=1,width=1,Tn=None):
    Tn=Tn or len(att); R=[]; cache={}
    for dom,cand in domains(nom).items():
        sel=calibrate(nom,cand,c,stride,width)
        for i,B in enumerate(BUD):
            r=dict(stream=name,domain=dom,B=B,c=c,n_cand=len(cand))
            for p in POL:
                t=sel[p][i]; r['thr_'+p]=t
                if t is None: continue
                if (p,t) not in cache:
                    x=(att>=t).astype(np.uint8); ev,_=events(x,c,p); N=native(ev,stride,width,Tn)
                    z=dict(att_support=float(x.mean()),nom_support=float((nom>=t).mean()),alarms=len(ev),duty=duty(N,Tn),det={u:detect(N,ep,u) for u in ('overlap','strict','near')})
                    if p!='coal': z['census']=census(x,c,p,ep,stride,width,Tn)
                    if p=='tr': z['cert']=certified(x,c,ep,stride,width,Tn)
                    cache[p,t]=z
                r[p]=cache[p,t]
            R.append(r)
    return R
def summary(R):
    o={'settings':len(R)}
    for p in POL:
        o['det_'+p]=[int(sum(r[p]['det'][u].sum() for r in R if p in r)) for u in ('overlap','strict','near')]
        o['nofeas_'+p]=sum(p not in r for r in R)
    A=[r for r in R if 'supp' in r and r['supp']['census']['adm']>0]; f=lambda Q:[[int(sum(r['supp']['census']['vul'][:,k].sum() for r in Q)),int(sum(r['supp']['census']['base'][:,k].sum() for r in Q))] for k in range(3)]
    o['supp_adm_settings']=len(A); o['supp_vul/base (ov,strict,near)']=f(A)
    Lw=[r for r in A if r['supp']['duty']<=0.05]; o['duty<=5%']=[len(Lw),f(Lw)]; Hi=[r for r in A if r['supp']['duty']>0.5]; o['duty>50%']=[len(Hi),f(Hi)]
    ids=set()
    for r in A: ids|={(r['stream'].split('_')[0],int(e)) for e in np.flatnonzero(r['supp']['census']['vul'][:,0])}
    o['distinct_vul_episodes']=len(ids); T=[r for r in R if 'tr' in r]
    o['tr_cert/det']=[int(sum((r['tr']['cert']&r['tr']['det']['overlap']).sum() for r in T)),int(sum(r['tr']['det']['overlap'].sum() for r in T))]
    o['tr_vul (ov,strict,near)']=[int(sum(r['tr']['census']['vul'][:,k].sum() for r in T)) for k in range(3)]
    o['additions_supp']=int(sum(r['supp']['census']['adm'] for r in A)); return o
