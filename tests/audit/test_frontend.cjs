// Built-in Node DOM harness. This checks rendering logic, not a real browser/layout.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const { test } = require('node:test');
const all = [];
class Element {
  constructor(tag='div') {
    this.tagName=tag.toUpperCase(); this.children=[]; this.dataset={}; this.attrs={}; this.listeners={};
    this.className=''; this._text=''; this.style={setProperty(){}}; all.push(this);
    this.classList={contains:x=>this.className.split(' ').includes(x),
      add:x=>{if(!this.classList.contains(x))this.className+=` ${x}`;},
      remove:x=>{this.className=this.className.split(' ').filter(c=>c!==x).join(' ');},
      toggle:(x,on)=>{const want=on??!this.classList.contains(x);this.classList[want?'add':'remove'](x);return want;}};
  }
  set textContent(value){this._text=String(value??'');this.children=[];}
  get textContent(){return this._text+this.children.map(c=>c.textContent??String(c)).join('');}
  append(...children){this.children.push(...children);}
  replaceChildren(...children){this.children=[];this._text='';this.append(...children);}
  setAttribute(k,v){this.attrs[k]=String(v);}
  getAttribute(k){return this.attrs[k]??null;}
  addEventListener(k,fn){this.listeners[k]=fn;}
  remove(){}
}
const ids=new Map();
const pipeline=['nlp','generation','verification','correction'].map(stage=>{const e=new Element('li');e.dataset.stage=stage;return e;});
const canvas=new Element('section');
const document={
  getElementById(id){if(!ids.has(id))ids.set(id,new Element());return ids.get(id);},
  createElement:tag=>new Element(tag),createTextNode:text=>({textContent:text}),body:new Element('body'),
  querySelectorAll(selector){if(selector==='.pipeline li')return pipeline;if(selector==='[data-original]')return all.filter(e=>'original' in e.dataset);return [];},
  querySelector(selector){if(selector==='.canvas')return canvas;const m=selector.match(/data-stage="([^"]+)"/);return m?pipeline.find(e=>e.dataset.stage===m[1]):null;}
};
const health={api_contract:'three-image-qwen-v4',restart_required:false,cuda_available:true};
const context={document,Node:Element,console,Blob,URL,AbortController,setTimeout,clearTimeout,
  crypto:require('node:crypto').webcrypto,fetch:async()=>({ok:true,json:async()=>health})};
vm.createContext(context);
vm.runInContext(fs.readFileSync('frontend/script.js','utf8')+'\nglobalThis.audit={state,hero,renderScene,renderResult,setView,showError};',context);
const ui=context.audit;
function fixture(){
  const prompt='Two red cups left of a blue book.';
  const report={score:0.5,passed:1,failed:1,unknown:0,coverage:1,unknown_rate:0,
    checks:[{kind:'count',requirement:'cup count = 2',observed:'1 confident',status:'fail',object_ids:[1]}],unverified:[],warnings:[]};
  return {original_prompt:prompt,base_seed:42,seeds:[42,43,44],accepted_correction_method:'transformer',
    backend:health,verification_enabled:true,best_attempt:2,errors:[],partial:false,
    scene:{objects:[{id:1,name:'cup',count:2,color:'red',attributes:['red']},{id:2,name:'book',count:1,color:'blue',attributes:['blue']}],
      relationships:[{subject_id:1,subject:'cup',object_id:2,object:'book',type:'left_of',verifiable:true}],context:[],refined_prompt:prompt},
    generation_config:{width:512,height:512},best_selection_reason:'Audit fixture',
    attempts:[1,2,3].map(attempt=>{const text=`Prompt ${attempt}`;return {attempt,seed:41+attempt,prompt:text,original_prompt:prompt,
      actual_generation_prompt:text,executed_method:'transformer',correction:{validated_prompt:text,executed_method:'transformer'},
      metadata:{actual_generation_prompt:text},report,verified:true,corrections:[],image_url:`/outputs/${attempt}.png`,
      boxes_url:`/outputs/boxes_${attempt}.png`,overlay_available:true,seconds:1};})};
}
function render(data){ui.state.request={seed:data.base_seed??42,correction_method:'transformer',prompt:data.original_prompt};ui.renderResult(data);}

test('hero preserves supplied metadata',()=>{
  ui.hero('/image.png',null,'Candidate','Seed 42');assert.equal(document.getElementById('metadata').textContent,'Seed 42');
});
test('graph displays subject then relation then object',()=>{
  ui.renderScene(fixture().scene,fixture().original_prompt);
  assert.match(document.getElementById('graph-relations').textContent,/#1 cup.*left of.*#2 book/);
});
test('error-only scene does not crash renderer',()=>{
  ui.renderScene({original_prompt:'A cup.',understanding:{fallback_reason:'invalid JSON'}},'A cup.');
  assert.match(document.getElementById('graph-objects').textContent,/No concrete objects/);
});
test('three prompts, images, scores and sequential seeds stay aligned',()=>{
  const data=fixture();render(data);
  const cards=document.getElementById('attempts').children;assert.equal(cards.length,3);
  cards.forEach((card,i)=>{assert.match(card.textContent,/Original Prompt/);assert.match(card.textContent,/Modified Prompt/);assert.match(card.textContent,new RegExp(`Prompt ${i+1}`));});
  assert.match(cards[1].className,/best/);assert.match(document.getElementById('metadata').textContent,/Seed 43/);
});
test('incorrect seed is rejected instead of displaying mismatched result',()=>{
  const data=fixture();data.attempts[1].seed=42;assert.throws(()=>render(data),/seed does not match/);
});
test('partial verification summary does not claim all images verified',()=>{
  const data=fixture();data.partial=true;data.attempts[2].verified=false;render(data);
  assert.match(document.getElementById('run-summary').textContent,/3 images generated; 2 verified/);
});
test('explicit fallback reason is visible',()=>{
  const data=fixture();data.attempts[1].correction.fallback_reason='Qwen schema rejected';render(data);
  assert.match(document.getElementById('attempts').children[1].textContent,/Qwen schema rejected/);
});
test('overlay toggle uses the corresponding detection image',()=>{
  render(fixture());ui.setView('overlay');
  assert.equal(document.getElementById('download-image').href,'/outputs/boxes_2.png');
  ui.setView('original');assert.equal(document.getElementById('download-image').href,'/outputs/2.png');
});
if(process.env.AUDIT_RUN_RESULT){
  test('actual saved backend run renders without contract/prompt/seed mismatch',()=>{
    const data=JSON.parse(fs.readFileSync(process.env.AUDIT_RUN_RESULT,'utf8'));render(data.result??data);
    assert.equal(document.getElementById('attempts').children.length,(data.result??data).attempts.length);
  });
}
