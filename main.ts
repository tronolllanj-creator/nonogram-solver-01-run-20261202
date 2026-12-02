import{readdirSync as rS,readFileSync as rFS,mkdirSync as mS,writeFileSync as wFS}from'node:fs';
let f=new Float64Array(2600);
let b=new Float64Array(2600);
let lP=new Float64Array(80);
let eP=new Int32Array(80);
let lP2=new Float64Array(80);
let rc=new Int8Array(80);
let rm=new Float64Array(80);
let ry=new Int32Array(40);
let D=0;
function la(a,b_){
let N=-1e100;
if(a===N)return b_;
if(b_===N)return a;
if(a<b_){let t=a;a=b_;b_=t;}
if(b_-a<-50)return a;
return a+Math.log1p(Math.exp(b_-a));
}
function dn(c,y,m,T){
let N=-1e100,n=c.length,k=y.length,W=k+1;
let ix=(i,j)=>i*W+j;
eP[0]=0;
for(let i=0;i<n;i++)eP[i+1]=eP[i]+(c[i]===2?1:0);
lP2[0]=0;
for(let i=0;i<n;i++)lP2[i+1]=lP2[i]+m[i];
T.fill(N,0,(n+1)*W);
T[ix(0,0)]=0;
for(let i=1;i<=n;i++)T[ix(i,0)]=c[i-1]!==1?T[ix(i-1,0)]:N;
for(let j=1;j<=k;j++){
let L=y[j-1];
for(let i=1;i<=n;i++){
let v=N;
if(c[i-1]!==1)v=la(v,T[ix(i-1,j)]);
let s=i-L;
if(s>=0&&eP[i]-eP[s]===0){
let p=N;
if(s===0)p=T[ix(0,j-1)];
else if(c[s-1]!==1)p=T[ix(s-1,j-1)];
if(p!==N)v=la(v,p+(lP2[i]-lP2[s]));
}
T[ix(i,j)]=v;
}
}
return T[ix(n,k)];
}
function M(c,y,m){
let N=-1e100,n=c.length,k=y.length,W=k+1;
let ix=(i,j)=>i*W+j;
let TOT=dn(c,y,m,f);
if(TOT===N)return null;
for(let i=0;i<n;i++){
rc[i]=c[n-1-i];
rm[i]=m[n-1-i];
}
for(let j=0;j<k;j++)ry[j]=y[k-1-j];
dn(rc.subarray(0,n),ry.subarray(0,k),rm.subarray(0,n),b);
eP[0]=0;
for(let i=0;i<n;i++)eP[i+1]=eP[i]+(c[i]===2?1:0);
lP2[0]=0;
for(let i=0;i<n;i++)lP2[i+1]=lP2[i]+m[i];
lP.fill(N,0,n);
for(let j=0;j<k;j++){
let L=y[j];
for(let s=0;s+L<=n;s++){
if(eP[s+L]-eP[s]!==0)continue;
let e=s+L;
let l=s===0?f[ix(0,j)]:(c[s-1]===1?N:f[ix(s-1,j)]);
if(l===N)continue;
let r=e===n?b[ix(0,k-j-1)]:(c[e]===1?N:b[ix(n-e-1,k-j-1)]);
if(r===N)continue;
let w=l+(lP2[e]-lP2[s])+r;
for(let p=s;p<e;p++)lP[p]=la(lP[p],w);
}
}
let P=new Float64Array(n);
for(let p=0;p<n;p++)P[p]=lP[p]===N?0:Math.exp(lP[p]-TOT);
return P;
}
function SL(c,y){
let P=M(c,y,new Float64Array(c.length));
if(!P)return false;
let th=1-1e-13;
for(let p=0;p<c.length;p++){
if(c[p]===0){
if(P[p]>th)c[p]=1;
else if(P[p]===0)c[p]=2;
}
}
return true;
}
function parse(t){
let a=t.split('\n');
let [w,h]=a[0].split(' ').map(Number);
let c=s=>{
s=(s??'').trim();
return s===''||s==='0'?[]:s.split(/\s+/).map(Number);
};
let r=[],o=[];
for(let i=0;i<h;i++)r.push(c(a[1+i]));
for(let j=0;j<w;j++)o.push(c(a[1+h+j]));
return{w,h,r,o};
}
function BP(p,g,it,R,C){
let{w:W,h:H,r,o}=p;
R=R?Float64Array.from(R):new Float64Array(W*H);
C=C?Float64Array.from(C):new Float64Array(W*H);
let lam=new Float64Array(Math.max(W,H));
let clamp=(x,lo,hi)=>x<lo?lo:x>hi?hi:x;
let logit=pp=>{
pp=clamp(pp,1e-9,1-1e-9);
return Math.log(pp/(1-pp));
};
let sigmoid=x=>1/(1+Math.exp(-x));
let cl=new Int8Array(Math.max(W,H));
for(let t=0;t<it;t++){
let md=0;
for(let y=0;y<H;y++){
cl.fill(0,0,W);
for(let x=0;x<W;x++)cl[x]=g[y*W+x];
for(let x=0;x<W;x++)lam[x]=C[y*W+x];
let Pline=M(cl.subarray(0,W),r[y],lam.subarray(0,W));
if(!Pline)return{P:null};
for(let x=0;x<W;x++){
let nv=clamp(logit(Pline[x])-C[y*W+x],-30,30);
md=Math.max(md,Math.abs(nv-R[y*W+x]));
R[y*W+x]=0.5*nv+0.5*R[y*W+x];
}
}
for(let x=0;x<W;x++){
cl.fill(0,0,H);
for(let y=0;y<H;y++)cl[y]=g[y*W+x];
for(let y=0;y<H;y++)lam[y]=R[y*W+x];
let Pline=M(cl.subarray(0,H),o[x],lam.subarray(0,H));
if(!Pline)return{P:null};
for(let y=0;y<H;y++){
let nv=clamp(logit(Pline[y])-R[y*W+x],-30,30);
md=Math.max(md,Math.abs(nv-C[y*W+x]));
C[y*W+x]=0.5*nv+0.5*C[y*W+x];
}
}
if(md<1e-3)break;
}
let P=new Float64Array(W*H);
for(let i=0;i<W*H;i++){
P[i]=g[i]===1?1:g[i]===2?0:sigmoid(R[i]+C[i]);
}
return{P,R,C};
}
function PG(p,g,seed){
let{w:W,h:H,r,o}=p;
let dirty=new Uint8Array(H+W);
let q=[];
if(seed===null){
for(let i=0;i<H+W;i++){
dirty[i]=1;
q.push(i);
}
}else{
for(let id of seed){
if(!dirty[id]){
dirty[id]=1;
q.push(id);
}
}
}
let head=0;
let buf=new Int8Array(Math.max(W,H));
while(head<q.length){
let id=q[head++];
dirty[id]=0;
let isR=id<H;
let i=isR?id:id-H;
let n=isR?W:H;
for(let k=0;k<n;k++)buf[k]=isR?g[i*W+k]:g[k*W+i];
let clues=isR?r[i]:o[i];
if(!SL(buf.subarray(0,n),clues))return'contradiction';
for(let k=0;k<n;k++){
let gi=isR?i*W+k:k*W+i;
if(g[gi]!==buf[k]){
g[gi]=buf[k];
let cr=isR?H+k:k;
if(!dirty[cr]){
dirty[cr]=1;
q.push(cr);
}
}
}
}
for(let i=0;i<g.length;i++)if(g[i]===0)return'ok';
return'solved';
}
function DFS(p,g,P,budget){
let{w:W,h:H}=p;
let order=[];
for(let i=0;i<g.length;i++)if(g[i]===0)order.push(i);
order.sort((a,b)=>Math.abs(P[b]-0.5)-Math.abs(P[a]-0.5)||a-b);
let nodes=0,hit=false;
let dfs=(x,seed)=>{
nodes++;
if(nodes>budget){hit=true;return false;}
if((nodes&1023)===0&&Date.now()>D){hit=true;return false;}
let st=PG(p,x,seed);
if(st==='solved')return true;
if(st==='contradiction')return false;
let idx=-1;
for(let i=0;i<order.length;i++){
if(x[order[i]]===0){idx=order[i];break;}
}
if(idx===-1)return false;
let likely=P[idx]>=0.5?1:2;
let vals=likely===1?[1,2]:[2,1];
let rr=Math.floor(idx/W),cc=idx%W;
for(let v of vals){
let g2=x.slice();
g2[idx]=v;
if(dfs(g2,[rr,H+cc])){
x.set(g2);
return true;
}
if(hit)return false;
}
return false;
};
let ok=dfs(g,null);
return{solved:ok,nodes,hit};
}
function solve(p,gdl){
let{w:W,h:H}=p;
let t0=Date.now();
let ladder=[[200,0.4],[100,0.45],[50,0.48]];
for(let[K,th]of ladder){
let g=new Int8Array(W*H);
let status='ok';
let rounds=0;
let wR=null,wC=null;
while(rounds<300){
rounds++;
if(Date.now()-t0>5000||Date.now()>gdl){status='timecap';break;}
let st=PG(p,g,null);
if(st==='solved')return{grid:g,solved:true};
if(st==='contradiction'){status='contradiction';break;}
let bp=BP(p,g,6,wR,wC);
if(!bp.P){status='contradiction';break;}
wR=bp.R;wC=bp.C;
let P=bp.P;
let cands=[];
for(let i=0;i<g.length;i++)if(g[i]===0)cands.push(i);
cands.sort((a,b)=>Math.abs(P[b]-0.5)-Math.abs(P[a]-0.5)||a-b);
let n=0;
for(let i of cands){
if(n>=K)break;
if(Math.abs(P[i]-0.5)<th)break;
g[i]=P[i]>=0.5?1:2;
n++;
}
if(n===0){status='stuck';break;}
}
if(status==='stuck'){
let bp=BP(p,g,6);
if(bp.P){
let g2=g.slice();
D=Math.min(t0+5000,gdl);
let r=DFS(p,g2,bp.P,50000);
if(r.solved)return{grid:g2,solved:true};
if(!r.hit)break;
}
}
}
let bp=BP(p,new Int8Array(W*H),120);
if(bp.P){
let g3=new Int8Array(W*H);
D=Math.min(t0+9000,gdl);
let r=DFS(p,g3,bp.P,500000);
if(r.solved)return{grid:g3,solved:true};
}
return{grid:null,solved:false};
}
function main(){
let inD=process.env.MAKEFUN_INPUT_DIR||'/input';
let outD=process.env.MAKEFUN_OUTPUT_DIR||'/output';
let gdl=Date.now()+55000;
for(let id of rS(inD).sort()){
let p=parse(rFS(inD+'/'+id+'/puzzle.txt','utf8'));
let{grid,solved}=solve(p,gdl);
let txt='';
for(let y=0;y<p.h;y++){
for(let x=0;x<p.w;x++){
txt+=(solved&&grid[y*p.w+x]===1)?'#':'.';
}
txt+='\n';
}
mS(outD+'/'+id,{recursive:true});
wFS(outD+'/'+id+'/solution.txt',txt);
}
}
main();
