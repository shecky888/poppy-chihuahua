// Kokoro neural speech, running entirely on the player's device.
// Model & library are open-weight Apache-2.0. No text is sent to a server.
import { KokoroTTS } from 'https://cdn.jsdelivr.net/npm/kokoro-js@1.2.1/dist/kokoro.web.js';
let modelPromise, generation=Promise.resolve(), latest=0;
const memory=new Map();let bytes=0;
function remember(text,samples,rate){
 const again=memory.get(text);if(again)bytes-=again.samples.byteLength;
 memory.delete(text);memory.set(text,{samples,rate});bytes+=samples.byteLength;
 while(bytes>24*1024*1024||memory.size>100){const k=memory.keys().next().value;bytes-=memory.get(k).samples.byteLength;memory.delete(k)}
}
function getModel(){
 return modelPromise ||= KokoroTTS.from_pretrained('onnx-community/Kokoro-82M-v1.0-ONNX',{
   dtype:'q8',device:'wasm',progress_callback:p=>{
     if(p.status==='progress'||p.status==='done'||p.status==='ready')postMessage({type:'progress',status:p.status,file:p.file||'',progress:p.progress||0});
   }
 }).catch(e=>{modelPromise=null;throw e;});
}
function failure(e,id=latest){postMessage({type:'error',id,message:String(e?.message||e).slice(0,240)})}
onmessage=e=>{
 const m=e.data;
 if(m.type==='preload'){getModel().then(()=>postMessage({type:'ready'})).catch(e=>failure(e,latest));return;}
 if(m.type==='cancel'){latest=m.id;return;}
 if(m.type!=='say')return;
 latest=m.id;
 const id=m.id;
 generation=generation.catch(()=>{}).then(async()=>{
   if(id!==latest)return;
   const tts=await getModel();
   if(id!==latest)return;
   postMessage({type:'ready'});
   for(const text of m.chunks){
     if(id!==latest)return;
     let hit=memory.get(text);
     if(!hit){
       const audio=await tts.generate(text,{voice:'af_heart',speed:0.98});
       hit={samples:new Float32Array(audio.audio),rate:audio.sampling_rate};
       if(!hit.samples.length||!Number.isFinite(hit.rate)||hit.rate<8000)throw Error('Empty neural narration');
       remember(text,hit.samples,hit.rate);
     }
     if(id!==latest)return;
     const samples=hit.samples.slice();
     postMessage({type:'chunk',id,text,samples,rate:hit.rate},[samples.buffer]);
   }
   if(id===latest)postMessage({type:'done',id});
 }).catch(e=>{if(id===latest)failure(e,id)});
};
