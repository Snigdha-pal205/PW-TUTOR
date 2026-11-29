/* Focused browser-independent checks for media formatting and safe reset. */
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const source=fs.readFileSync('ui/index.html','utf8').match(/<script>([\s\S]*?)<\/script>/)[1];
function fixture(status=200){
  const nodes=new Map(),storage=new Map(),requests=[];
  function element(){return {hidden:false,textContent:'',title:'',value:'',dataset:{},style:{},firstElementChild:{textContent:''},classList:{toggle(){}},append(){},addEventListener(){},setAttribute(){},removeAttribute(name){this[name]=''},pause(){this.paused=true},load(){this.loaded=true},querySelector(selector){return this.children[selector]||(this.children[selector]={textContent:''})},children:{}}}
  const get=id=>{if(!nodes.has(id))nodes.set(id,element());return nodes.get(id)};
  const sandbox={document:{getElementById:get,querySelector:get,querySelectorAll:()=>[],createElement:element},sessionStorage:{getItem:k=>storage.get(k)||null,setItem:(k,v)=>storage.set(k,v),removeItem:k=>storage.delete(k)},location:{href:'http://127.0.0.1:8000/'},URL,console,setTimeout(){},fetch:async(path)=>{requests.push(path);if(path==='/api/reset')return {ok:status===200,status,json:async()=>({error:'Busy'})};return {ok:true,status:200,json:async()=>({running:false,progress:0,stage:'Ready',detail:'',output:null,error:null,logs:[]}),headers:{get:()=>null}}}};
  vm.createContext(sandbox);vm.runInContext(source,sandbox);return {sandbox,nodes,storage,requests};
}
(async()=>{
  for(const status of [200,404]){
    const {sandbox,nodes,storage,requests}=fixture(status);await new Promise(resolve=>setImmediate(resolve));
    vm.runInContext("files={audio:{token:'audio'},slide:{token:'slide'}};lastOutput='saved-video';currentOutput={token:'saved-video'};lastSnapshotKey='saved-video';busy=false;",sandbox);
    await nodes.get('clearLesson').onclick();
    assert.equal(vm.runInContext('Object.keys(files).length',sandbox),0);
    assert.equal(vm.runInContext('lastOutput',sandbox),'');assert.equal(nodes.get('outputInfo').hidden,true);
    assert.equal(nodes.get('videoPlayer').paused,true);assert.equal(nodes.get('audioPlayer').paused,true);
    assert.equal(storage.get('pw-tutor-cleared-state'),'saved-video');
    assert.equal(vm.runInContext("applyIgnoredState({running:false,output:{token:'saved-video'},logs:[]}).output",sandbox),null);
    assert.equal(vm.runInContext("applyIgnoredState({running:true,output:null,logs:[]}).running",sandbox),true);
    assert(!requests.includes('/api/generate'));
  }
  const {sandbox,nodes,requests}=fixture();await new Promise(resolve=>setImmediate(resolve));
  vm.runInContext("busy=true;files={audio:{token:'audio'}}",sandbox);const before=requests.length;
  await nodes.get('clearLesson').onclick();assert.equal(requests.length,before);assert.equal(vm.runInContext('files.audio.token',sandbox),'audio');
  assert.equal(vm.runInContext('formatDuration(70.805)',sandbox),'1:10');
  assert.equal(vm.runInContext('formatDuration(3661.7)',sandbox),'1:01:01');
  assert.equal(vm.runInContext('formatFileSize(1022170)',sandbox),'1.02 MB');
  assert.equal(vm.runInContext('formatFileSize(0)',sandbox),'0 B');
  console.log('PASS: actual size/time formatting, reset, legacy-server reset, media stop, refresh protection and running-job protection.');
})().catch(error=>{console.error(error);process.exitCode=1});
