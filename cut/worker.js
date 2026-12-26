// 人像去背：MODNet（Apache-2.0）在背景執行緒跑，不會卡住畫面
importScripts('ort.wasm.min.js');
const here=self.location.href.replace(/[^/]*$/,'');
ort.env.wasm.numThreads=1;
// .wasm 執行檔約 15 MB，從 jsDelivr 載；版本要和這裡的 ort.wasm.min.js 一致
ort.env.wasm.wasmPaths={mjs:here+'ort-wasm-simd-threaded.mjs',wasm:'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort-wasm-simd-threaded.wasm'};
let ses=null;
// 模型切成 5 個 .js（base64），因為有些網站空間不肯送 .onnx 檔
self.MODEL=[];
async function load(n){
  const parts=[];let size=0;
  for(let i=1;i<=n;i++){postMessage({load:i,total:n});importScripts('model-'+i+'.js');const s=atob(MODEL.pop()),u=new Uint8Array(s.length);for(let k=0;k<s.length;k++)u[k]=s.charCodeAt(k);parts.push(u);size+=u.length}
  const u=new Uint8Array(size);let o=0;for(const p of parts){u.set(p,o);o+=p.length}
  ses=await ort.InferenceSession.create(u,{executionProviders:['wasm'],graphOptimizationLevel:'all'})}

// 縮小成模型尺寸（面積平均），數值換到 -1..1
function shrink(d,w,h,W,H){const out=new Float32Array(3*W*H),N=W*H;
  for(let y=0;y<H;y++){const y0=y*h/H|0,y1=Math.max(y0+1,(y+1)*h/H|0);for(let x=0;x<W;x++){const x0=x*w/W|0,x1=Math.max(x0+1,(x+1)*w/W|0);let r=0,g=0,b=0,n=0;
    for(let j=y0;j<y1;j++)for(let i=x0;i<x1;i++){const k=(j*w+i)*4;r+=d[k];g+=d[k+1];b+=d[k+2];n++}
    const p=y*W+x;out[p]=r/n/127.5-1;out[N+p]=g/n/127.5-1;out[2*N+p]=b/n/127.5-1}}return out}

// 只留人：拿掉和主體不相連的小碎塊
function clean(m,W,H){const lab=new Int32Array(W*H),area=[0],q=new Int32Array(W*H);let c=0;
  for(let s=0;s<W*H;s++){if(lab[s]||m[s]<.12)continue;c++;let a=0,t=0,e=0;q[e++]=s;lab[s]=c;
    while(t<e){const p=q[t++],x=p%W;if(m[p]>.5)a++;for(const n of [x?p-1:-1,x<W-1?p+1:-1,p-W,p+W])if(n>=0&&n<W*H&&!lab[n]&&m[n]>=.12){lab[n]=c;q[e++]=n}}area.push(a)}
  const big=Math.max(...area);for(let p=0;p<W*H;p++)if(lab[p]&&area[lab[p]]<big*.04)m[p]=0;else if(!lab[p])m[p]=0}

function enlarge(m,W,H,w,h){const o=new Float32Array(w*h);for(let y=0;y<h;y++){const fy=Math.max(0,Math.min(H-1,(y+.5)*H/h-.5)),y0=fy|0,y1=Math.min(H-1,y0+1),ty=fy-y0;for(let x=0;x<w;x++){const fx=Math.max(0,Math.min(W-1,(x+.5)*W/w-.5)),x0=fx|0,x1=Math.min(W-1,x0+1),tx=fx-x0;
  o[y*w+x]=(m[y0*W+x0]*(1-tx)+m[y0*W+x1]*tx)*(1-ty)+(m[y1*W+x0]*(1-tx)+m[y1*W+x1]*tx)*ty}}return o}

function blur(a,w,h,r){const t=new Float32Array(w*h),o=new Float32Array(w*h);
  for(let y=0;y<h;y++){let s=0;for(let x=-r;x<w;x++){if(x+r<w)s+=a[y*w+x+r];if(x-r-1>=0)s-=a[y*w+x-r-1];if(x>=0)t[y*w+x]=s}}
  for(let x=0;x<w;x++){let s=0;for(let y=-r;y<h;y++){if(y+r<h)s+=t[(y+r)*w+x];if(y-r-1>=0)s-=t[(y-r-1)*w+x];if(y>=0)o[y*w+x]=s}}return o}

// 邊緣去染色：把頭髮和肩膀邊緣混到的原背景顏色換回人物本身的顏色
function decolor(d,a,w,h){const n=w*h,r=10,A=blur(a,w,h,r),inv=new Float32Array(n);for(let i=0;i<n;i++)inv[i]=1-a[i];const V=blur(inv,w,h,r),f=new Float32Array(n),b=new Float32Array(n);
  for(let c=0;c<3;c++){for(let i=0;i<n;i++){const v=d[i*4+c];f[i]=v*a[i];b[i]=v*inv[i]}const F=blur(f,w,h,r),B=blur(b,w,h,r);
    for(let i=0;i<n;i++){const q=a[i];if(q<=.004||q>=.996)continue;const fg=F[i]/(A[i]+1e-3),bg=B[i]/(V[i]+1e-3);d[i*4+c]=fg+q*(d[i*4+c]-q*fg-(1-q)*bg)}}}

async function cut({id,buf,w,h,W,H}){const d=new Uint8ClampedArray(buf),t=new ort.Tensor('float32',shrink(d,w,h,W,H),[1,3,H,W]);
  const r=await ses.run({[ses.inputNames[0]]:t}),m=Float32Array.from(r[ses.outputNames[0]].data);clean(m,W,H);
  const a=enlarge(m,W,H,w,h);for(let i=0;i<a.length;i++){let v=(a[i]-.06)/.88;a[i]=v<0?0:v>1?1:v}
  decolor(d,a,w,h);for(let i=0;i<a.length;i++)d[i*4+3]=a[i]*255;
  postMessage({id,buf:d.buffer},[d.buffer])}

let line=Promise.resolve(); // 一張一張排隊處理
onmessage=e=>{const m=e.data;line=line.then(()=>m.model?load(m.model).then(()=>postMessage({ready:true})):cut(m)).catch(x=>postMessage({id:m.id,error:String(x&&x.message||x)}))};
