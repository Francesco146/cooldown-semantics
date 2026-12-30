#!/usr/bin/env python3
"""Independent read-only witness recomputation. No import of the production implementation."""
import argparse, hashlib, json, pathlib, sys
import numpy as np

PIN_ENVELOPE = 'f66e9e9bf838786dae5b2491dac1a8d861e7217bc87a2e15aa797f4bfead38b9'
PIN_INPUT_MANIFEST = 'f58f74b7e750fd3c57212dba6627020733106c827960f7a58d5fabca2998e2a8'

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for piece in iter(lambda:f.read(1024*1024),b''):h.update(piece)
    return h.hexdigest()

def intervals_from_true(mask):
    idx=np.flatnonzero(mask)
    if not len(idx):return []
    breaks=np.flatnonzero(np.diff(idx)>1)
    starts=np.r_[0,breaks+1]; ends=np.r_[breaks,len(idx)-1]
    return [(int(idx[i]),int(idx[j])) for i,j in zip(starts,ends)]

def stage(points, T, d=2,g=5,m=2):
    runs=intervals_from_true(points)
    out=[]
    for a,b in runs:
        a=max(0,a-d); b=min(T-1,b+d)
        if out and a-out[-1][1]-1<=g:out[-1]=(out[-1][0],max(b,out[-1][1]))
        else:out.append((a,b))
    return [(a,b) for a,b in out if b-a+1>=m]

def emit(iv,c=10):
    out=[]; last=None
    for a,b in iv:
        if last is None or a-last-1>c:q=a
        else:q=last+c+1
        if q<=b:
            out.append((q,b));last=b
    return out

def coverage(iv,T,stride=1,width=1):
    # Mask is a direct representation of the union, independent of the census kernel's set routines.
    mask=np.zeros(T,dtype=np.bool_)
    for a,b in iv:
        l=a*stride;r=min(T,b*stride+width)
        if l<T and r>l:mask[l:r]=True
    return mask

def episode_detected(cover_mask,labels):
    # Credited episode IDs determined by an independent run decomposition.
    return [bool(cover_mask[a:b+1].any()) for a,b in intervals_from_true(labels!=0)]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--inputs',required=True,type=pathlib.Path)
    ap.add_argument('--envelope',required=True,type=pathlib.Path)
    ap.add_argument('--output',required=True,type=pathlib.Path)
    ap.add_argument('--scope',choices=['primary','all'],default='primary')
    args=ap.parse_args()
    errors=[]; checked=0; report_summary={}; detail=[]
    if digest(args.envelope)!=PIN_ENVELOPE:
        sys.exit('FAIL: envelope raw-file SHA-256 differs from the pinned original')
    j=json.loads(args.envelope.read_text())
    if j['provenance']['manifest_sha256']!=PIN_INPUT_MANIFEST:sys.exit('FAIL: input manifest provenance mismatch')
    needed={}
    chosen=[r for r in j['reports'] if args.scope=='all' or ('::self::' in r['cell_key'])]
    arrdir=args.inputs/'arrays'
    for r in chosen:
        fn=f"{r['stream'].split('_')[0]}_{r['role']}_{r['stream'].split('_',1)[1]}.npy"
        needed[fn]=j['provenance']['inputs'].get(fn)
        if r['role']=='attack':
            data=r['stream'].split('_')[0]; label=f'{data}_attack_labels'+('_windowed' if r['stride']!=1 else '')+'.npy'
            needed[label]=j['provenance']['inputs'].get(label)
    for name,sha in needed.items():
        if not sha or not (arrdir/name).is_file() or digest(arrdir/name)!=sha:
            sys.exit(f'FAIL: missing/unverified input {name}')
    for i,r in enumerate(chosen):
        stream=r['stream']; data,det=stream.split('_',1)
        name=f"{data}_{r['role']}_{det}.npy"
        if name not in report_summary:
            report_summary[name]=[0,0]
        score=np.load(arrdir/name,mmap_mode='r')
        T=len(score)
        threshold=float.fromhex(r['threshold_hex'])
        points=np.asarray(score>=threshold,dtype=np.bool_)
        if T!=r['T']:errors.append(f'{r["cell_key"]}/{r["role"]}: horizon differs')
        ev0=emit(stage(points,T))
        TN= T if r['stride']==1 else (449912 if data=='swat' and r['role']=='attack' else 172800 if data=='wadi' and r['role']=='attack' else 236700 if data=='swat' else 604801)
        if r['stride']!=1 and r['role']=='nominal':
            TN=236700 if data=='swat' else 604801
        base_s=coverage(ev0,T)
        base_n=coverage(ev0,TN,r['stride'],r['width'])
        if r['role']=='attack':
            label=f'{data}_attack_labels'+('_windowed' if r['stride']!=1 else '')+'.npy'
            labels=np.load(arrdir/label,mmap_mode='r')
            if len(labels)!=TN:errors.append(f'{r["cell_key"]}: label horizon mismatch')
            det_old=episode_detected(base_n,labels)
        for what in ('score','native','attack','D'):
            w=r['witnesses'][what]
            if w is None:continue
            p=w['p']
            if not (0<=p<T) or points[p]:
                errors.append(f'{r["cell_key"]}/{r["role"]}/{what}: inadmissible witness p={p}');continue
            newpts=points.copy();newpts[p]=True
            ev1=emit(stage(newpts,T))
            new_s=coverage(ev1,T)
            new_n=coverage(ev1,TN,r['stride'],r['width'])
            lost_s=np.flatnonzero(base_s & ~new_s).tolist()
            lost_n=np.flatnonzero(base_n & ~new_n).tolist()
            gained_n=np.flatnonzero(~base_n & new_n).tolist()
            quantities={'score':len(lost_s),'native':len(lost_n)}
            if r['role']=='attack':
                quantities['attack']=int(np.count_nonzero((base_n & ~new_n) & (labels!=0)))
                det_new=episode_detected(new_n,labels)
                quantities['D']=sum(a and not b for a,b in zip(det_old,det_new))
            if quantities[what]!=w['value']:
                errors.append(f'{r["cell_key"]}/{r["role"]}/{what}: independent value {quantities[what]} != witness {w["value"]}')
            for field,val in [('lost_score',lost_s),('lost_native',lost_n),('gained_native',gained_n)]:
                if w[field]!=val:errors.append(f'{r["cell_key"]}/{r["role"]}/{what}: {field} differs')
            if p!=r['argmax_'+what]:
                errors.append(f'{r["cell_key"]}/{r["role"]}/{what}: argmax differs')
            checked+=1
        report_summary[name][0]+=1
        report_summary[name][1]+=1 if r['role']=='attack' and r['L_attack']>0 else 0
        if (i+1)%24==0:print(f'Progress: {i+1}/{len(chosen)} report rows',flush=True)
    result={'verdict':'PASS_WITNESS_RECONSTRUCTION' if not errors else 'FAIL_WITNESS_RECONSTRUCTION',
            'scope':args.scope,'report_rows':len(chosen),'witnesses_checked':checked,
            'envelope_sha256':PIN_ENVELOPE,'input_files_verified':len(needed),
            'errors':errors[:100],'error_count':len(errors),
            'limitations':['Witness-specific independent recomputation; not exhaustive census or independent proof of reported global maxima/histograms.',
                           'Primary detection uses overlap with native coverage.'],
            'reports_by_stream_role':report_summary}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(f"RESULT: {result['verdict']}")
    print(f"REPORTS: {len(chosen)} | WITNESSES: {checked} | VERIFIED INPUTS: {len(needed)} | ERRORS: {len(errors)}")
    print('REPORT:',args.output)
    if errors:print('FIRST ERROR:',errors[0])
    return 0 if not errors else 1
if __name__=='__main__':sys.exit(main())
