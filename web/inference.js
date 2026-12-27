// HAWI: CPU ResNet-18. One worker per page, no input sent to a server.
const data = {"paddy":{"labels":["BD70","Bd30","Bd33","Bd34","Bd49","Bd51","Bd52","Bd56","Bd57","Bd72","Bd75","Bd76","Bd79","Bd85","Bd87","Bd91","Bd93","Bd95","Binadhan07","Binadhan08","Binadhan10","Binadhan11","Binadhan12","Binadhan14","Binadhan16","Binadhan17","Binadhan19","Binadhan20","Binadhan21","Binadhan23","Binadhan24","Binadhan25","Binadhan26","Br22","Br23"],"mean":[0.485,0.456,0.406],"std":[0.229,0.224,0.225],"source":"7bf17bb8b922023bb962a499af80aaa174af6382c7cb0ce65bc627fc0dcf4bca","bytes":44758668,"sha256":"1d04197f5a81cd693707b22f8993a03d3ee74fe7d1e8e5eafb97d43fefe2a25d"},"mango":{"labels":["Amrapali","Ashshina Classic","Ashshina Zhinuk","Banana Mango","Bari-11","Bari-4","Fazli Classic","Fazli Shurmai","Gourmoti","Harivanga","Himsagor","Katimon","Langra","Rupali","Shada"],"mean":[0.485,0.456,0.406],"std":[0.229,0.224,0.225],"source":"bda4234d6f282370567d8dcc98f4d07d5f79d7421af96614c7e4bc0e4a83fbca","bytes":44717628,"sha256":"4db7ffe74eee459ff4917e25502011c4a00c291fbcad92220432e58bae6347f6"}};
const base = "https://raw.githubusercontent.com/f2024ai006-code/HAWI-s-Projects/1be87cc1cf719833b886bcba8e0ede756efeb292/browser-models/";
let current, net;
async function weights(crop) {
  if (current===crop && net) return net;
  const desc=data[crop];
  const key=base+crop+'.bin';
  let cache=null;try{cache=await caches.open("hawi-v1")}catch{}
  let reply=cache && await cache.match(key).catch(()=>null);
  const local=!!reply;
  if (!reply) reply=await fetch(key,{credentials:"omit"});
  if(!reply.ok) throw Error("Model download failed. Check your internet connection and try again.");
  const raw=new Uint8Array(desc.bytes);
  const reader=reply.body.getReader();
  let n=0,last=-1;
  for (;;) {
    const {done,value}=await reader.read();
    if(done)break;
    raw.set(value,n);n+=value.length;
    const p=Math.floor(100*n/desc.bytes);
    if(p!==last) {postMessage({progress:(local?"Loading":"Downloading")+" model · "+p+"%"}); last=p}
  }
  const digest=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',raw)),v=>v.toString(16).padStart(2,'0')).join('');
  if(n!==desc.bytes || digest!==desc.sha256) {
    if(cache) await cache.delete(key);
    throw Error("The model did not pass verification. Please retry.");
  }
  if(!local && cache)cache.put(key,new Response(raw)).catch(()=>null);
  const a=new Float32Array(raw.buffer);
  let pos=0;
  const read=n=>{let part=a.subarray(pos,pos+n);pos+=n;return part};
  function layer(ci,co,k,s=1){
    return {ci,co,k,s,w:read(k*k*ci*co),b:read(co)};
  }
  const stem=layer(3,64,7,2),blocks=[];let ci=64;
  for(let co of [64,64,128,128,256,256,512,512]){
    const change=co!==ci;
    blocks.push([layer(ci,co,3,change?2:1),layer(co,co,3),change?layer(ci,co,1,2):null]);
    ci=co;
  }
  const count=desc.labels.length;
  const fc=read(count*512),bias=read(count);
  if(pos!==a.length)throw Error("Model dimensions do not match.");
  current=crop;net={stem,blocks,fc,bias,desc};return net;
}
function conv(x,size,{ci,co,k,s,w,b},relu,skip){
  const n=size/s, pad=k>>1,depth=k*k*ci;
  const out=new Float32Array(n*n*co),patch=new Float32Array(depth);
  let ix=0;
  for(let y=0;y<n;y++)for(let xx=0;xx<n;xx++){
    patch.fill(0);
    for(let v=0;v<k;v++){
      const row=y*s+v-pad;
      if(row<0||row>=size)continue;
      const start=xx*s-pad,lo=Math.max(0,-start),hi=Math.min(k,size-start);
      let q=(row*size+start+lo)*ci,at=(v*k+lo)*ci;
      for(let a=0;a<(hi-lo)*ci;a++)patch[at++]=x[q++];
    }
    let r=0;
    for(let j=0;j<co;j+=8) {
      let v0=b[j],v1=b[j+1],v2=b[j+2],v3=b[j+3],v4=b[j+4],v5=b[j+5],v6=b[j+6],v7=b[j+7];
      for(let z=0;z<depth;z++) {
        const f=patch[z];
        v0+=f*w[r];v1+=f*w[r+1];v2+=f*w[r+2];v3+=f*w[r+3];
        v4+=f*w[r+4];v5+=f*w[r+5];v6+=f*w[r+6];v7+=f*w[r+7];r+=8;
      }
      out[ix++]=v0;out[ix++]=v1;out[ix++]=v2;out[ix++]=v3;
      out[ix++]=v4;out[ix++]=v5;out[ix++]=v6;out[ix++]=v7;
    }
  }
  if(skip)for(let p=0;p<out.length;p++)out[p]=Math.max(0,out[p]+skip[p]);
  else if(relu)for(let p=0;p<out.length;p++)if(out[p]<0)out[p]=0;
  return out;
}
function pool(x){
  const result=new Float32Array(32*32*64);
  for(let y=0;y<32;y++)for(let u=0;u<32;u++){
    let q=(y*32+u)*64;
    for(let r=Math.max(0,y*2-1);r<=y*2+1;r++)for(let t=Math.max(0,u*2-1);t<=u*2+1;t++){
      let g=(r*64+t)*64;
      for(let c=0;c<64;c++)if(x[g+c]>result[q+c])result[q+c]=x[g+c];
    }
  }
  return result;
}
// Separable bilinear resize with a widened filter for reduction and 8-bit rounding after each axis.
function axis(m,n) {
  const ratio=m/n,scale=Math.max(1,ratio);
  return Array.from({length:n},(_,i)=>{
    let center=(i+.5)*ratio,lo=Math.max(0,Math.floor(center-scale+.5)),hi=Math.min(m,Math.floor(center+scale+.5));
    let w=[],sum=0;
    for(let j=lo;j<hi;j++) {let f=Math.max(0,1-Math.abs((j+.5-center)/scale));w.push(f);sum+=f}
    return [lo,w.map(v=>Math.round(v/sum*4194304))];
  });
}
function evenRound(x){const f=Math.floor(x);return (x-f===.5&&!(f%2))?f:Math.round(x)}
function prepare(p,w,h){
  let W=Math.max(1,evenRound(128*w/Math.max(w,h))),H=Math.max(1,evenRound(128*h/Math.max(w,h)));
  let X=evenRound((128-W)/2),Y=evenRound((128-H)/2);
  const cols=axis(w,W),rows=axis(h,H);
  const rgb=new Uint8Array(128*128*3);
  // Pillow reduces tall portraits vertically first. Intermediate 8-bit rounding
  // makes these two orders distinguishable on detailed fruit surfaces.
  if(h>2*w && h>H){
    const temp=new Uint8Array(H*w*3);
    for(let y=0;y<H;y++)for(let x=0;x<w;x++){
      const [start,coef]=rows[y];
      for(let c=0;c<3;c++){
        let t=2097152;
        for(let k=0;k<coef.length;k++)t+=coef[k]*p[((start+k)*w+x)*4+c];
        temp[(y*w+x)*3+c]=Math.min(255,Math.floor(t/4194304));
      }
    }
    for(let y=0;y<H;y++)for(let x=0;x<W;x++){
      const [start,coef]=cols[x];
      for(let c=0;c<3;c++){
        let t=2097152;
        for(let k=0;k<coef.length;k++)t+=coef[k]*temp[(y*w+start+k)*3+c];
        rgb[((y+Y)*128+x+X)*3+c]=Math.min(255,Math.floor(t/4194304));
      }
    }
    return rgb;
  }
  const temp=new Uint8Array(h*W*3);
  for(let y=0;y<h;y++)for(let x=0;x<W;x++){
    const [start,coef]=cols[x];
    for(let c=0;c<3;c++){let t=2097152;for(let k=0;k<coef.length;k++)t+=coef[k]*p[(y*w+start+k)*4+c];temp[(y*W+x)*3+c]=Math.min(255,Math.floor(t/4194304))}
  }
  for(let y=0;y<H;y++)for(let x=0;x<W;x++){
    const [start,coef]=rows[y];
    for(let c=0;c<3;c++){let t=2097152;for(let k=0;k<coef.length;k++)t+=coef[k]*temp[((start+k)*W+x)*3+c];rgb[((y+Y)*128+x+X)*3+c]=Math.min(255,Math.floor(t/4194304))}
  }
  return rgb;
}
function inference(rgb,m) {
  let {stem,blocks,fc,bias,desc}=m;
  let z=new Float32Array(rgb.length);
  for(let i=0;i<z.length;i++)z[i]=(rgb[i]/255-desc.mean[i%3])/desc.std[i%3];
  z=pool(conv(z,128,stem,true));let size=32;
  for(let [a,b,d] of blocks){
    const skip=d?conv(z,size,d,false):z;
    const y=conv(z,size,a,true);size/=a.s;
    z=conv(y,size,b,true,skip);
  }
  const avg=new Float64Array(512);
  for(let i=0;i<z.length;i++)avg[i%512]+=z[i]/16;
  const scores=Array.from(bias,(s,j)=>{for(let k=0;k<512;k++)s+=avg[k]*fc[j*512+k];return s});
  const order=scores.map((s,i)=>i).sort((i,j)=>scores[j]-scores[i]);
  const ex=scores.map(s=>Math.exp(s-scores[order[0]])),sum=ex.reduce((a,b)=>a+b);
  const top=Object.fromEntries(order.slice(0,3).map(j=>[desc.labels[j],ex[j]/sum]));
  const map=new Float32Array(16);
  for(let i=0;i<16;i++){let a=0;for(let k=0;k<512;k++)a+=fc[order[0]*512+k]*z[i*512+k];map[i]=Math.max(0,a)}
  const peak=Math.max(1e-9,...map),overlay=new Uint8ClampedArray(128*128*4),orange=[255,133,22];
  for(let i=0;i<128*128;i++){
    let x=Math.max(0,Math.min(3,(i%128+.5)/32-.5)),y=Math.max(0,Math.min(3,((i>>7)+.5)/32-.5));
    let u=Math.min(2,Math.floor(x)),v=Math.min(2,Math.floor(y)),j=4*v+u;
    x-=u;y-=v;
    const a=.6*((1-y)*((1-x)*map[j]+x*map[j+1])+y*((1-x)*map[j+4]+x*map[j+5]))/peak;
    for(let k=0;k<3;k++)overlay[i*4+k]=Math.floor((1-a)*rgb[i*3+k]+a*orange[k]);
    overlay[i*4+3]=255;
  }
  return {top,label:desc.labels[order[0]],overlay};
}
self.onmessage=async({data:{crop,pixels,width,height,rev}})=>{
 try{
    const rgb=prepare(pixels,width,height);
    const model=await weights(crop);
    postMessage({progress:"Classifying…"});
    const result=inference(rgb,model);
    postMessage({...result,rev},[result.overlay.buffer]);
 }catch(err){postMessage({rev,error:err.message})}
};

