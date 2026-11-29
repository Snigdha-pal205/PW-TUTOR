const {test}=require('node:test');
const assert=require('node:assert/strict');
const session=require('../api/session.js');
function response(){return {headers:{},setHeader(k,v){this.headers[k]=v},status(n){this.code=n;return this},json(v){this.body=v;return this}}}
test('session API guards methods, configuration, password and worker failures',async()=>{
 const env={...process.env},original=global.fetch;
 try{
  let r=response();await session({method:'GET'},r);assert.equal(r.code,405);
  delete process.env.PW_WORKER_URL;r=response();await session({method:'POST'},r);assert.equal(r.code,503);
  Object.assign(process.env,{PW_WORKER_URL:'https://worker.example',PW_WORKER_SECRET:'secret',PW_ACCESS_PASSWORD:'workspace'});
  r=response();await session({method:'POST',body:{password:'wrong'}},r);assert.equal(r.code,401);
  global.fetch=async(url,options)=>{assert.equal(options.headers.Authorization,'Bearer secret');return {ok:true,json:async()=>({token:'scoped',expires_at:123})}};
  r=response();await session({method:'POST',body:{password:'workspace'}},r);assert.equal(r.code,200);assert.equal(r.body.worker_url,'https://worker.example');assert.equal(r.body.token,'scoped');assert(!JSON.stringify(r.body).includes('secret'));
  global.fetch=async()=>{throw Error('network')};r=response();await session({method:'POST',body:{password:'workspace'}},r);assert.equal(r.code,503);
 }finally{process.env=env;global.fetch=original}
});
