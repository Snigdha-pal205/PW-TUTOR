const {test}=require('node:test'),assert=require('node:assert/strict'),vm=require('node:vm'),fs=require('node:fs');
test('hosted connection keeps scoped session, rewrites media and sends auth only to worker APIs',async()=>{
 const storage=new Map(),calls=[];
 const fakeFetch=async(url,options={})=>{
  calls.push([url,options]);
  if(url==='/api/session')return new Response(JSON.stringify({token:'session-token',expires_at:Date.now()/1000+3600,worker_url:'https://worker.example'}),{headers:{'Content-Type':'application/json'}});
  if(url==='https://worker.example/api/sample')return new Response(JSON.stringify({slide:{token:'a',url:'/media/a'},audio:{token:'b',url:'/media/b'}}),{headers:{'Content-Type':'application/json'}});
  return new Response('{}');
 };
 const context={window:{fetch:fakeFetch},sessionStorage:{getItem:k=>storage.get(k)||null,setItem:(k,v)=>storage.set(k,v),removeItem:k=>storage.delete(k)},Headers,Response,Date,JSON,Error};
 vm.createContext(context);vm.runInContext(fs.readFileSync('web/connection.js','utf8'),context);
 const response=await context.window.fetch('/api/sample',{method:'POST',headers:{'X-PW-Studio':'1'},body:'{}'});
 const data=await response.json();assert.equal(data.slide.url,'https://worker.example/media/a');
 assert.equal(calls[1][1].headers.get('Authorization'),'Bearer session-token');
 await context.window.fetch('/api/state');assert.equal(calls.filter(c=>c[0]==='/api/session').length,1);
 await context.window.fetch(data.slide.url,{headers:{Range:'bytes=0-0'}});
 assert.equal(calls.at(-1)[1].headers.Authorization,undefined);
 assert(storage.get('pw-worker-session').includes('session-token'));
});
