/* Keep the hosted studio on the same UI, with isolated worker sessions. */
(()=>{
 const originalFetch=window.fetch.bind(window);
 let session=null,connecting=null;
 try{session=JSON.parse(sessionStorage.getItem('pw-worker-session')||'null')}catch{}
 async function connect(){
  if(session&&session.expires_at*1000>Date.now()+30000)return session;
  if(connecting)return connecting;
  connecting=(async()=>{
   let password=sessionStorage.getItem('pw-web-access')||'';
   let response=await originalFetch('/api/session',{method:'POST',headers:{'Content-Type':'application/json','X-PW-Studio':'1'},body:JSON.stringify({password})});
   if(response.status===401){password=await askPassword();response=await originalFetch('/api/session',{method:'POST',headers:{'Content-Type':'application/json','X-PW-Studio':'1'},body:JSON.stringify({password})});}
   const data=await response.json();
   if(!response.ok)throw Error(data.error||'The video worker is unavailable.');
   sessionStorage.setItem('pw-web-access',password);session=data;sessionStorage.setItem('pw-worker-session',JSON.stringify(data));return data;
  })().finally(()=>{connecting=null});return connecting;
 }
 function askPassword(){return new Promise(resolve=>{
  const dialog=document.createElement('dialog');dialog.className='access-dialog';
  dialog.innerHTML='<form method="dialog"><h2>Open your studio</h2><p>Enter the workspace password set by the owner.</p><label>Password<input type="password" name="password" autocomplete="current-password" required></label><button class="primary" type="submit">Continue</button></form>';
  document.body.append(dialog);dialog.querySelector('form').onsubmit=e=>{e.preventDefault();const value=dialog.querySelector('input').value;dialog.close();dialog.remove();resolve(value)};
  dialog.addEventListener('cancel',e=>e.preventDefault());dialog.showModal();
 })}
 window.fetch=async(input,options={})=>{
  if(typeof input!=='string'||!input.startsWith('/api/')||input==='/api/session')return originalFetch(input,options);
  const s=await connect();const headers=new Headers(options.headers);headers.set('Authorization','Bearer '+s.token);
  const response=await originalFetch(s.worker_url+input,{...options,headers});
  if(response.status===401){session=null;sessionStorage.removeItem('pw-worker-session');throw Error('Session expired. Refresh to reconnect.');}
  const type=response.headers.get('Content-Type')||'';
  if(!type.includes('application/json'))return response;
  const data=await response.json();
  function media(value){if(!value||typeof value!=='object')return;for(const [key,item] of Object.entries(value)){if(key==='url'&&typeof item==='string'&&item.startsWith('/media/'))value[key]=s.worker_url+item;else media(item)}}media(data);
  return new Response(JSON.stringify(data),{status:response.status,headers:response.headers});
 };
})();
