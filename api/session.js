const crypto = require('node:crypto');
function equal(a,b){const x=crypto.createHash('sha256').update(a).digest(),y=crypto.createHash('sha256').update(b).digest();return crypto.timingSafeEqual(x,y)}
module.exports=async(req,res)=>{
 res.setHeader('Cache-Control','no-store');
 if(req.method!=='POST'){res.setHeader('Allow','POST');return res.status(405).json({error:'Use POST.'})}
 const {PW_WORKER_URL,PW_WORKER_SECRET,PW_ACCESS_PASSWORD}=process.env;
 if(!PW_WORKER_URL||!PW_WORKER_SECRET||!PW_ACCESS_PASSWORD)return res.status(503).json({error:'Configure the worker URL, worker secret and workspace password in Vercel.'});
 let data=req.body;
 try{if(typeof data==='string')data=JSON.parse(data)}catch{return res.status(400).json({error:'Invalid request.'})}
 if(typeof data?.password!=='string'||data.password.length>1024||!equal(data.password,PW_ACCESS_PASSWORD))return res.status(401).json({error:'Incorrect workspace password.'});
 try{
  const url=new URL(PW_WORKER_URL);if(url.protocol!=='https:'&&url.hostname!=='127.0.0.1'&&url.hostname!=='localhost')throw Error('Use HTTPS for the worker.');
  const response=await fetch(new URL('/api/sessions',url),{method:'POST',headers:{Authorization:'Bearer '+PW_WORKER_SECRET},signal:AbortSignal.timeout(20000)});
  if(!response.ok)return res.status(503).json({error:'The video worker could not start a session. Check worker readiness and credentials.'});
  const session=await response.json();return res.status(200).json({...session,worker_url:url.origin});
 }catch{return res.status(503).json({error:'Cannot reach the video worker. Check PW_WORKER_URL and worker health.'})}
};
