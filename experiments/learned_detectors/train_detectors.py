"""Train AE or CNN with the unmodified classes of Fung et al. (ESORICS 2022) and score the calibration and attack segments.
usage: train_detectors.py REPO DATA.npz OUT.npz {AE|CNN} SEED      DATA.npz holds fit, nominal (calibration), attack
The output parent directory must exist or is created by this script."""
import sys,time,json,numpy as np,os
os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
repo,data,out,kind,seed=sys.argv[1:5]+[int(sys.argv[5])]; sys.path.insert(0,repo)
from pathlib import Path
Path(out).parent.mkdir(parents=True, exist_ok=True)
import tensorflow as tf
tf.keras.utils.set_random_seed(seed); tf.config.experimental.enable_op_determinism()
from detector import autoencoder,cnn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
z=np.load(data); sc=StandardScaler().fit(z['fit']); X=sc.transform(z['fit']); P={k:sc.transform(z[k]) for k in ('nominal','attack')}; n=X.shape[1]; t=time.time()
if kind=='AE':
    m=autoencoder.AEED(nI=n,nH=5,cf=2.5); m.create_model(); tr,va=train_test_split(X,test_size=0.2,random_state=42,shuffle=True)
    m.train(tr,validation_data=(va,va),use_callbacks=True,batch_size=512,epochs=100,verbose=2)
    S={k:((m.inner.predict(v,batch_size=8192,verbose=0)-v)**2).mean(1).astype(np.float64) for k,v in P.items()}
else:
    H=200; m=cnn.ConvNN(nI=n,units=32,history=H,layers=8,kernel=3); m.create_model(); X=X.astype(np.float32)
    idx=np.arange(H,len(X)-1); tr,va=train_test_split(idx,test_size=1-0.8,random_state=42,shuffle=True)
    fit=m.inner.fit; bk=tf.keras.callbacks.BackupAndRestore(out+'.bk'); m.inner.fit=lambda *a,**q: fit(*a,**{**q,'callbacks':q['callbacks']+[bk]})   # one safety copy per epoch
    m.train_by_idx(X,tr,va,validation_data=True,use_callbacks=True,batch_size=512,epochs=20,steps_per_epoch=len(tr)//512,validation_steps=len(va)//512,verbose=2)
    S={}
    for k,v in P.items():
        w=np.lib.stride_tricks.sliding_window_view(v.astype(np.float32),H,axis=0).transpose(0,2,1); N=len(v)-H-1; e=np.empty(N)
        for i in range(0,N,4096): j=min(i+4096,N); e[i:j]=((m.inner.predict_on_batch(np.ascontiguousarray(w[i:j]))-v[i+H+1:j+H+1])**2).mean(1)
        S[k]=e   # e[i] is the error on sample i+H+1
m.inner.save(out.replace('.npz','.keras')); np.savez(out,**S,mean=sc.mean_,scale=sc.scale_)
print('done',kind,seed,round(time.time()-t),'s',{k:(len(v),len(np.unique(v)),float(np.isfinite(v).all())) for k,v in S.items()},flush=True)
