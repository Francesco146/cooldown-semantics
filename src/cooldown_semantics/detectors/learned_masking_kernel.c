// Independent kernel: calibration sweep and single-addition census (regular eventizer, m<=d+1).
#include <stdlib.h>
#include <string.h>
typedef long long i64;
// clusters of raw positives whose consecutive points lie at most P=2d+g+1 apart; stage interval = [first-d,last+d] clipped
static int lob(const int*x,int n,int v){int lo=0,hi=n;while(lo<hi){int k=(lo+hi)/2;if(x[k]<=v)lo=k+1;else hi=k;}return lo-1;} // last idx with x<=v
static void metr(const int*f,const int*l,int n,int d,int T,int c,int pol,int*cnt,i64*cov){
  int E=0;i64 C=0;int rho=0;
  for(int i=0;i<n;i++){int a=f[i]-d;if(a<0)a=0;int b=l[i]+d;if(b>T-1)b=T-1;
    if(i==0||a-rho-1>c){E++;C+=b-a+1;rho=b;continue;}
    if(pol==1){C+=b-rho;rho=b;}
    else if(pol==0){int s=rho+c+1;if(s<=b){E++;C+=b-s+1;rho=b;}}}
  *cnt=E;*cov=C;}
// order: positions by descending score; ptr[j]: number of positions with score>=cand[j]. sel[pol*nB+b]=lowest feasible candidate index or -1
void sweep(const int*order,const int*ptr,int K,int T,int d,int g,int c,double hours,const double*B,int nB,double gam,int*sel){
  int P=2*d+g+1;int*f=malloc(sizeof(int)*(T/2+2)),*l=malloc(sizeof(int)*(T/2+2));int n=0,q=0;
  for(int i=0;i<3*nB;i++)sel[i]=-1;
  for(int j=K-1;j>=0;j--){
    while(q<ptr[j]){int p=order[q++];int i=lob(f,n,p);
      if(i>=0&&p<=l[i])continue;
      int L=(i>=0&&p-l[i]<=P),R=(i+1<n&&f[i+1]-p<=P);
      if(L&&R){l[i]=l[i+1];memmove(f+i+1,f+i+2,sizeof(int)*(n-i-2));memmove(l+i+1,l+i+2,sizeof(int)*(n-i-2));n--;}
      else if(L)l[i]=p;else if(R)f[i+1]=p;
      else{memmove(f+i+2,f+i+1,sizeof(int)*(n-i-1));memmove(l+i+2,l+i+1,sizeof(int)*(n-i-1));f[i+1]=l[i+1]=p;n++;}}
    for(int pol=0;pol<3;pol++){int e;i64 cv;metr(f,l,n,d,T,c,pol,&e,&cv);
      if((double)cv/T<=gam)for(int b=0;b<nB;b++)if(e/hours<=B[b])sel[pol*nB+b]=j;}}
  free(f);free(l);}
static int emit(const int*a,const int*b,int n,int c,int pol,int*oa,int*ob){int k=0,rho=0;
  for(int i=0;i<n;i++){if(k==0||a[i]-rho-1>c){oa[k]=a[i];ob[k++]=b[i];rho=b[i];continue;}
    if(pol==1){ob[k-1]=b[i];rho=b[i];}else if(pol==0){int s=rho+c+1;if(s<=b[i]){oa[k]=s;ob[k++]=b[i];rho=b[i];}}}return k;}
int events(const unsigned char*x,int T,int d,int g,int c,int pol,int*oa,int*ob,int*sa,int*sb,int*nst){
  int P=2*d+g+1,n=0,last=-1000000000;
  for(int t=0;t<T;t++)if(x[t]){if(t-last>P){sa[n]=t-d<0?0:t-d;n++;}last=t;sb[n-1]=t+d>T-1?T-1:t+d;}
  *nst=n;return emit(sa,sb,n,c,pol,oa,ob);}
// detection of episode [on,en] in native units by list of events
static int det1(int a,int b,int s,int w,int Tn,int on,int en,int rule){i64 l=(i64)a*s,r=(i64)b*s+w-1;if(l>=Tn)return 0;if(r>Tn-1)r=Tn-1;
  if(rule==0)return l<=en&&r>=on;if(rule==1)return l<=en&&r>=on&&l>=on;return l<=en&&r>=on-30;}
// census. vul[e*3+r]=1 if episode e, detected at baseline under rule r, is lost by some addition. best[r]=max simultaneous losses; bestp[r]=position
i64 census(const unsigned char*x,int T,int d,int g,int c,int pol,int s,int w,int Tn,const int*on,const int*en,int ne,
           int*base,int*vul,int*best,int*bestp,i64*maxlost,i64*nlossy,int*firstp){
  int P=2*d+g+1;int cap=T/2+4;int*sa=malloc(4*cap),*sb=malloc(4*cap),*ea=malloc(4*cap),*eb=malloc(4*cap),*anc=malloc(4*(cap+1)),*cntb=malloc(4*(cap+1)),*na=malloc(4*cap),*nb=malloc(4*cap);
  int n;int k=events(x,T,d,g,c,pol,ea,eb,sa,sb,&n);
  // anchors and counts before each stage interval (rho=-inf encoded as -1e9)
  int rho=-1000000000,m=0;for(int i=0;i<n;i++){anc[i]=rho;cntb[i]=m;if(sa[i]-rho-1>c){m++;rho=sb[i];}else if(pol==0){if(rho+c+1<=sb[i]){m++;rho=sb[i];}}}anc[n]=rho;cntb[n]=m;
  for(int e=0;e<ne;e++)for(int r=0;r<3;r++){int h=0;for(int i=0;i<k&&!h;i++)h=det1(ea[i],eb[i],s,w,Tn,on[e],en[e],r);base[e*3+r]=h;vul[e*3+r]=0;firstp[e*3+r]=-1;}
  for(int r=0;r<3;r++){best[r]=0;bestp[r]=-1;}
  *maxlost=0;*nlossy=0;i64 adm=0;int cur=-1;
  for(int p=0;p<T;p++){if(x[p])continue;adm++;
    int a=p-d<0?0:p-d,b=p+d>T-1?T-1:p+d;
    while(cur+1<n&&sa[cur+1]<=a)cur++;               // last stage interval starting at or before a
    int lo=cur+1,hi=cur;                              // affected range [lo,hi] of stage intervals
    if(cur>=0&&a-sb[cur]-1<=g)lo=cur;
    int A=a,Bb=b;
    if(lo==cur&&lo>=0){A=sa[lo];if(sb[lo]>Bb)Bb=sb[lo];hi=lo;}
    int j=(lo==cur&&lo>=0)?cur+1:cur+1;
    while(j<n&&sa[j]-Bb-1<=g){if(sb[j]>Bb)Bb=sb[j];hi=j;j++;}
    if(hi<lo)hi=lo-1;
    if(hi==lo&&A==sa[lo]&&Bb==sb[lo])continue;        // unchanged stage
    int ro=anc[lo],rn=anc[lo],k0=cntb[lo],nn=0;
    // new block
    if(A-rn-1>c){na[nn]=A;nb[nn++]=Bb;rn=Bb;}else if(pol==0&&rn+c+1<=Bb){na[nn]=rn+c+1;nb[nn++]=Bb;rn=Bb;}
    int i=hi+1;ro=anc[i];
    while(i<n&&ro!=rn){if(sa[i]-rn-1>c){na[nn]=sa[i];nb[nn++]=sb[i];rn=sb[i];}else if(pol==0&&rn+c+1<=sb[i]){na[nn]=rn+c+1;nb[nn++]=sb[i];rn=sb[i];}
      i++;ro=anc[i];}
    int k1=cntb[i];
    // lost score positions: old events k0..k1-1 minus new events
    i64 lost=0;int q=0;for(int u=k0;u<k1;u++){int st=ea[u];while(q<nn&&nb[q]<st)q++;int z=q;while(z<nn&&na[z]<=eb[u]){if(na[z]>st)lost+=na[z]-st;if(nb[z]+1>st)st=nb[z]+1;if(st>eb[u])break;z++;}if(st<=eb[u])lost+=eb[u]-st+1;}
    if(lost>*maxlost)*maxlost=lost;if(lost>0)(*nlossy)++;
    if(k1==k0)continue;
    int los[3]={0,0,0};
    for(int e=0;e<ne;e++)for(int r=0;r<3;r++){if(!base[e*3+r])continue;
      int was=0;for(int u=k0;u<k1&&!was;u++)was=det1(ea[u],eb[u],s,w,Tn,on[e],en[e],r);if(!was)continue;
      int h=0;for(int u=0;u<nn&&!h;u++)h=det1(na[u],nb[u],s,w,Tn,on[e],en[e],r);
      for(int u=k0-1;u>=0&&!h;u--){h=det1(ea[u],eb[u],s,w,Tn,on[e],en[e],r);if((i64)eb[u]*s+w-1<on[e]-31)break;}
      for(int u=k1;u<k&&!h;u++){h=det1(ea[u],eb[u],s,w,Tn,on[e],en[e],r);if((i64)ea[u]*s>en[e])break;}
      if(!h){if(!vul[e*3+r])firstp[e*3+r]=p;vul[e*3+r]=1;los[r]++;}}
    for(int r=0;r<3;r++)if(los[r]>best[r]){best[r]=los[r];bestp[r]=p;}}
  free(sa);free(sb);free(ea);free(eb);free(anc);free(cntb);free(na);free(nb);return adm;}
