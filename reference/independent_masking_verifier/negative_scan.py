#!/usr/bin/env python3
"""Independent exhaustive negative-claim scanner. Independent of the production kernel.
Read-only inputs. Frozen scope: 48 attack self rows, D everywhere, two zero
L_attack cells, native bound 24 on all 16 windowed rows.
"""
import argparse,bisect,hashlib,json,pathlib,sys,time,importlib.util
import numpy as np
# Explicit local import works under python3 -I (isolated mode).
_OPERATOR=pathlib.Path(__file__).resolve().with_name('audit_witness.py')
_spec=importlib.util.spec_from_file_location('audit_witness',_OPERATOR)
W=importlib.util.module_from_spec(_spec)
sys.modules['audit_witness']=W
_spec.loader.exec_module(W)

CODE_VERSION='v1'
PIN_OPERATOR='c36b905a2b63ce17c4cd9e84d160ae7cc57e958191a4cdedf1f7f487ee3c525a'

def sha(path):return W.digest(path)

def events_with_idx(stages,c=10):
    ev=[]; last=None; states=[]
    for i,(a,b) in enumerate(stages):
        q=a if last is None or a-last-1>c else last+c+1
        if q<=b:ev.append((q,b,i));last=b
        states.append(last)
    return ev,states

def merge_intervals(seq):
    res=[]
    for a,b in sorted(seq):
        if res and a<=res[-1][1]+1:res[-1]=(res[-1][0],max(b,res[-1][1]))
        else:res.append((a,b))
    return res

def subtraction(left,right):
    right=merge_intervals(right);ans=[]
    for a,b in merge_intervals(left):
        x=a
        for u,v in right:
            if v<x:continue
            if u>b:break
            if u>x:ans.append((x,min(b,u-1)))
            x=max(x,v+1)
            if x>b:break
        if x<=b:ans.append((x,b))
    return ans

def native(ev,TN,stride,width):
    return [(max(0,a*stride),min(TN-1,b*stride+width-1)) for a,b,*_ in ev if a*stride<TN]

def overlapping(sorted_intervals,a,b):
    # Sorted by start; nonoverlapping here for emitted-event intervals.
    starts=[iv[0] for iv in sorted_intervals]
    k=max(0,bisect.bisect_left(starts,a)-2)
    while k<len(sorted_intervals) and sorted_intervals[k][0]<=b:
        u,v=sorted_intervals[k][:2]
        if v>=a:yield k
        k+=1

def affected(st,p,T,d=2,g=5):
    """Exact local stage replacement for one new positive, on precomputed stages."""
    a=max(0,p-d);b=min(T-1,p+d)
    ends=[iv[1] for iv in st]
    i=bisect.bisect_left(ends,a-g-1)
    j=i
    while j<len(st) and st[j][0]<=b+g+1:
        a=min(a,st[j][0]);b=max(b,st[j][1]);j+=1
    return i,j,(a,b)

def event_change(st,base_ev,states,p,T,starts,ends):
    a=max(0,p-2);b=min(T-1,p+2)
    i=bisect.bisect_left(ends,a-6)
    j=i
    while j<len(st) and st[j][0]<=b+6:
        a=min(a,st[j][0]);b=max(b,st[j][1]);j+=1
    if j==i+1 and st[i]==(a,b):return [],[],i,j
    previous=states[i-1] if i else None
    updated=[]
    q=a if previous is None or a-previous-1>10 else previous+11
    if q<=b:updated.append((q,b));previous=b
    stop=j
    for k in range(j,len(st)):
        a0,b0=st[k]
        q=a0 if previous is None or a0-previous-1>10 else previous+11
        if q<=b0:updated.append((q,b0));previous=b0
        stop=k+1
        if previous==states[k]:break
    old=[(a,b) for a,b,idx in base_ev if i<=idx<stop]
    return old,updated,i,stop

def metric_at_p(ctx,p,needD=True,episode_pair_counter=None):
    st,ev,states,T,TN,stride,width,labels,eps,epends,old_detected,base_native,pts,ends,base_native_ends,base_event_stage=ctx
    old,new,i,stop=event_change(st,ev,states,p,T,None,ends)
    if not old and not new:return (0,0,0)
    old_n=native(old,TN,stride,width);new_n=native(new,TN,stride,width)
    # Exact removed events: baseline events whose source stage index is in [i,stop).
    lo=bisect.bisect_left(base_event_stage,i); hi=bisect.bisect_left(base_event_stage,stop)
    if not old_n:return (0,0,0)
    unaffected=[]
    min_a=min(a for a,b in old_n);max_b=max(b for a,b in old_n)
    z=bisect.bisect_left(base_native_ends,min_a)
    while z<len(base_native) and base_native[z][0]<=max_b:
        if z<lo or z>=hi:unaffected.append(base_native[z])
        z+=1
    loss=subtraction(old_n,new_n+unaffected)
    loss_count=sum(b-a+1 for a,b in loss)
    attack=sum(int(np.count_nonzero(labels[a:b+1])) for a,b in loss) if loss else 0
    D=0
    if needD and loss:
        candidates=set()
        for a,b in loss:
            k=bisect.bisect_left(epends,a)
            while k<len(eps) and eps[k][0]<=b:
                candidates.add(k);k+=1
        for k in candidates:
            if not old_detected[k]:continue
            if episode_pair_counter is not None:episode_pair_counter[0]+=1
            a,b=eps[k]
            if any(u<=b and v>=a for u,v in new_n):continue
            z=bisect.bisect_left(base_native_ends,a)
            found=False
            while z<len(base_native) and base_native[z][0]<=b:
                if z<lo or z>=hi:found=True;break
                z+=1
            if found:continue
            D+=1
    return (loss_count,attack,D)

def build_context(score,threshold,labels,stride,width,TN):
    T=len(score); pts=np.asarray(score>=threshold,dtype=np.bool_)
    st=W.stage(pts,T);ev,states=events_with_idx(st)
    base_native=native(ev,TN,stride,width)
    eps=W.intervals_from_true(labels!=0)
    epends=[b for a,b in eps]
    old_detected=[any(u<=b and v>=a for u,v in base_native) for a,b in eps]
    ends=[b for a,b in st]
    return (st,ev,states,T,TN,stride,width,labels,eps,epends,old_detected,base_native,pts,ends,[v for u,v in base_native],[idx for u,v,idx in ev])

def run(args,completed_cells):
    env=args.envelope; inputs=args.inputs
    if sha(pathlib.Path(W.__file__))!=PIN_OPERATOR:raise ValueError('Independent operator changed: prior witness validation does not transfer')
    if sha(env)!=W.PIN_ENVELOPE:raise ValueError('Envelope SHA differs')
    j=json.loads(env.read_text());rows=[r for r in j['reports'] if r['role']=='attack' and r['threshold_source']=='self']
    assert len(rows)==48
    # Bind all 23 historical files, not merely the ones used by the scan.
    inventory={('arrays/'+name):sha for name,sha in j['provenance']['inputs'].items()}
    inventory.update({'calib/'+name+'/calibration.csv':sha for name,sha in j['provenance']['calibration_sources'].items()})
    inventory['MASKING_CENSUS_STAGE_A_THRESHOLD_PANEL_48_2026-10-27.csv']=j['provenance']['panel_sha256']
    if len(inventory)!=23:raise ValueError('23-file input inventory incomplete')
    for rel,dg in inventory.items():
        if sha(inputs/rel)!=dg:raise ValueError('Historical input mismatch: '+rel)
    expected={}
    for r in rows:
        stream=r['stream'];dataset,det=stream.split('_',1)
        for fn in [f'{dataset}_attack_{det}.npy',f'{dataset}_attack_labels'+('_windowed' if r['stride']!=1 else '')+'.npy']:
            f=inputs/'arrays'/fn
            if sha(f)!=j['provenance']['inputs'][fn]:raise ValueError(f'Input SHA invalid {fn}')
    results=[];start=time.monotonic()
    for count,r in enumerate(rows,1):
        dataset,det=r['stream'].split('_',1)
        score=np.load(inputs/'arrays'/f'{dataset}_attack_{det}.npy',mmap_mode='r')
        labels=np.load(inputs/'arrays'/(f'{dataset}_attack_labels'+('_windowed' if r['stride']!=1 else '')+'.npy'),mmap_mode='r')
        ctx=build_context(score,float.fromhex(r['threshold_hex']),labels,r['stride'],r['width'],len(labels))
        pts=ctx[12];n=0;maxD=0;maxN=0;maxA=0;firstD=None
        episodes=len(ctx[8]);baseline_detected=sum(ctx[10]);episode_pairs_checked=[0]
        expected_episodes=35 if dataset=='swat' else 14
        if episodes!=expected_episodes:raise ValueError(f'Episode-count mismatch {r["cell_key"]}: {episodes}!={expected_episodes}')
        witness_indices={w['p'] for w in r['witnesses'].values() if w is not None}
        baseline_score=W.coverage(W.emit(W.stage(pts,len(pts))),len(pts))
        witnessed=set()
        for p in range(len(pts)):
            if pts[p]:continue
            n+=1
            native_loss,attack_loss,D=metric_at_p(ctx,p,episode_pair_counter=episode_pairs_checked)
            if D>maxD:maxD=D;firstD=p
            if native_loss>maxN:maxN=native_loss
            if attack_loss>maxA:maxA=attack_loss
            if p in witness_indices:
                witnessed.add(p)
                for what,w in r['witnesses'].items():
                    if w is not None and w['p']==p and what in ('native','attack','D'):
                        val={'native':native_loss,'attack':attack_loss,'D':D}[what]
                        if val!=w['value']:raise ValueError(f'Witness mismatch {r["cell_key"]} {what} p={p}: {val}!={w["value"]}')
        if n!=r['n_admissible'] or witnessed!=witness_indices:raise ValueError('Position census or witness mismatch')
        if r['L_attack']>0 and (baseline_detected==0 or episode_pairs_checked[0]==0):
            raise ValueError(f'Vacuous D verification {r["cell_key"]}: baseline_detected={baseline_detected}, episode_pairs_checked={episode_pairs_checked[0]}')
        if maxD!=r['D']:raise ValueError(f'D mismatch {r["cell_key"]}: {maxD}!={r["D"]}; first p={firstD}')
        if r['stream']=='wadi_windowed' and r['budget_per_hour']==0.1 and (maxA!=0 or r['L_attack']!=0):raise ValueError('L_attack=0 mismatch')
        if r['stride']!=1 and (maxN!=24 or maxN!=r['L_total_native']):raise ValueError('windowed native maximum mismatch')
        results.append({'cell_key':r['cell_key'],'positions':n,'D':maxD,'L_native':maxN if r['stride']!=1 else None,'L_attack':maxA if r['stream']=='wadi_windowed' and r['budget_per_hour']==0.1 else None,'witness_points_matched':len(witnessed),'episodes_total':episodes,'episodes_detected_before':baseline_detected,'position_episode_pairs_checked':episode_pairs_checked[0]})
        completed_cells.append(r['cell_key'])
        print(f'PASS {count}/48 {r["cell_key"]}  {n} positions',flush=True)
    outcome={'verdict':'PASS_NEGATIVE_CLAIMS','rows':results,'completed_cells':completed_cells,'elapsed_seconds':round(time.monotonic()-start,2),'envelope_sha256':sha(env),'source_sha256':sha(pathlib.Path(__file__)),'operator_sha256':sha(pathlib.Path(W.__file__))}
    args.output.write_text(json.dumps(outcome,indent=2)+'\n')
    print('RESULT: PASS_NEGATIVE_CLAIMS; 48 cells; report:',args.output)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--inputs',type=pathlib.Path,required=True)
    ap.add_argument('--envelope',type=pathlib.Path,required=True)
    ap.add_argument('--output',type=pathlib.Path,required=True)
    ap.add_argument('--authorised',action='store_true',help='User separately approved the exact frozen hashes')
    args=ap.parse_args()
    if not args.authorised:
        print('NOT AUTHORISED: requires explicit --authorised after approval of SHA-256 pins',file=sys.stderr)
        return 2
    completed_cells=[]
    try:
        sys.modules['negative_scan']=sys.modules[__name__]
        spec=importlib.util.spec_from_file_location('preflight',pathlib.Path(__file__).resolve().with_name('preflight.py'))
        preflight=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(preflight)
        if preflight.main()!=0:raise ValueError('Synthetic preflight did not PASS')
        run(args,completed_cells)
        return 0
    except Exception as e:
        record={'verdict':'FAIL_NEGATIVE_CLAIMS','error':str(e),'completed_cells':completed_cells,'completed_cells_count':len(completed_cells),'source_sha256':sha(pathlib.Path(__file__)),'operator_sha256':sha(pathlib.Path(W.__file__))}
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(record,indent=2)+'\n')
        print('FAIL:',str(e),file=sys.stderr)
        return 1
if __name__=='__main__':sys.exit(main())
