/* Local production-build preview including the Vercel session endpoint. */
const http=require('node:http'),fs=require('node:fs'),path=require('node:path');
const session=require('../api/session.js');
const root=path.resolve(__dirname,'../dist');
const types={'.html':'text/html; charset=utf-8','.js':'text/javascript','.png':'image/png','.woff2':'font/woff2','.txt':'text/plain'};
http.createServer(async(req,res)=>{
 res.status=n=>{res.statusCode=n;return res};res.json=data=>{res.setHeader('Content-Type','application/json');res.end(JSON.stringify(data))};
 const route=new URL(req.url,'http://localhost').pathname;
 if(route==='/api/session'){
  let body='';for await(const chunk of req){body+=chunk;if(body.length>4096)return res.status(413).json({error:'Request too large.'})}
  req.body=body;return session(req,res);
 }
 if(req.method!=='GET')return res.status(405).end();
 const file=path.resolve(root,'.'+(route==='/'?'/index.html':route));
 if(!file.startsWith(root+path.sep)||!fs.existsSync(file)||!fs.statSync(file).isFile())return res.status(404).end();
 res.setHeader('Content-Type',types[path.extname(file)]||'application/octet-stream');
 fs.createReadStream(file).pipe(res);
}).listen(Number(process.env.WEB_PORT||3000),'127.0.0.1',()=>console.log('Web preview: http://127.0.0.1:'+(process.env.WEB_PORT||3000)));
