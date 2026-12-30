#!/usr/bin/env python3
"""Synthetic-only tests and benchmark; never reads real data."""
import json, time, random, pathlib, hashlib
import numpy as np
import negative_scan as N
import audit_witness as W

def exercise(T,indices,p,episode,stride=1,width=1):
    pts=np.zeros(T,dtype=np.bool_);pts[indices]=True
    labels=np.zeros(T*stride,dtype=np.int8);labels[episode[0]:episode[1]+1]=1
    ctx=N.build_context(pts.astype(float),.5,labels,stride,width,len(labels))
    actual=N.metric_at_p(ctx,p)
    before=W.coverage(W.emit(W.stage(pts,T)),len(labels),stride,width)
    pts[p]=True
    after=W.coverage(W.emit(W.stage(pts,T)),len(labels),stride,width)
    lost=before & ~after
    full=(int(lost.sum()),int(np.count_nonzero(lost & (labels!=0))),sum(a and not b for a,b in zip(W.episode_detected(before,labels),W.episode_detected(after,labels))))
    assert actual==full,(actual,full)
    return actual,int(np.count_nonzero(lost & (labels!=0)))>0, bool(before[episode[0]:episode[1]+1].any()),bool(after[episode[0]:episode[1]+1].any())

def main():
    # Both §4 counterexamples refute the incorrect lost-set shortcut.
    a=exercise(12,[11],0,(0,9))
    assert a[0][2]==0 and a[1] and a[2] and a[3],a
    b=exercise(243,[10,108,131],95,(599,858),8,8)
    assert b[0][2]==0 and b[1] and b[2] and b[3],b
    c=exercise(12,[11],0,(9,9))
    assert c[0][2]==1 and c[2] and not c[3],c
    example=np.zeros(12,bool);example[11]=True
    labels=np.zeros(12,np.int8);labels[9]=1
    counter=[0];result=N.metric_at_p(N.build_context(example.astype(float),.5,labels,1,1,12),0,episode_pair_counter=counter)
    assert result[2]==1 and counter[0]>0,(result,counter)
    random.seed(20261101); n=0
    for stride,width in [(1,1),(8,8),(8,64)]:
        for t in range(90):
            T=random.randint(16,170);pts=np.array([random.random()<random.choice([.01,.04,.13,.31]) for _ in range(T)],bool)
            labels=np.array([random.random()<.2 for _ in range(T*stride)],np.int8)
            ctx=N.build_context(pts.astype(float),.5,labels,stride,width,len(labels))
            old=W.coverage(W.emit(W.stage(pts,T)),len(labels),stride,width)
            det=W.episode_detected(old,labels)
            for p in np.flatnonzero(~pts):
                actual=N.metric_at_p(ctx,int(p))
                q=pts.copy();q[p]=True
                new=W.coverage(W.emit(W.stage(q,T)),len(labels),stride,width)
                lost=old & ~new
                expected=(int(lost.sum()),int(np.count_nonzero(lost&(labels!=0))),sum(x and not y for x,y in zip(det,W.episode_detected(new,labels))))
                assert actual==expected,(T,t,p,actual,expected)
                n+=1
    # This benchmark is a synthetic throughput observation, never an upper runtime bound.
    T=30000;pts=np.zeros(T,bool);pts[::270]=True;labels=np.zeros(T,np.int8);labels[100:140]=1
    ctx=N.build_context(pts.astype(float),.5,labels,1,1,T)
    start=time.monotonic();q=0
    for p in np.flatnonzero(~pts):N.metric_at_p(ctx,int(p));q+=1
    seconds=time.monotonic()-start
    print('SYNTHETIC TESTS: PASS (2 negative shortcuts, 1 D>0, '+str(n)+' random differential positions)')
    print('SYNTHETIC BENCHMARK: '+str(q)+' positions in '+f'{seconds:.2f}'+' s ('+f'{q/max(seconds,1e-8):.0f}'+' positions/s); NOT A REAL-RUN BOUND')
    return 0
if __name__=='__main__':raise SystemExit(main())
