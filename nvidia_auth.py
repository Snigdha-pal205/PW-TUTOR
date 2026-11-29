"""Early NVIDIA credential checks, shared across jobs without logging secrets."""
import hashlib
import json
import os
from threading import Lock
import time
from urllib.error import HTTPError,URLError
from urllib.request import Request,urlopen

_cache={}
_lock=Lock()

def normalize_key(value):
    key=value.strip()
    if key.startswith('NVIDIA_API_KEY='):key=key.partition('=')[2].strip()
    if len(key)>1 and key[0]==key[-1] and key[0] in ('\"',"'"):key=key[1:-1].strip()
    if not key or any(not ('!'<=c<='~') for c in key):raise ValueError('The NVIDIA credential is missing or malformed.')
    return key

def verify_key(value):
    from nvidia_planner import ENDPOINT,DEFAULT_MODEL,tls_context
    key=normalize_key(value);model=os.environ.get('NVIDIA_MODEL','').strip() or DEFAULT_MODEL
    identity=hashlib.sha256((model+'\0'+key).encode()).hexdigest()
    with _lock:
        previous=_cache.get(identity)
        if previous and time.monotonic()<previous[0]:
            if previous[1]:raise RuntimeError(previous[1])
            return
        payload={'model':model,'messages':[{'role':'user','content':'Reply OK.'}],'max_tokens':64}
        if model==DEFAULT_MODEL:payload['chat_template_kwargs']={'enable_thinking':False}
        request=Request(ENDPOINT,data=json.dumps(payload).encode(),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
        try:
            with urlopen(request,context=tls_context(),timeout=20) as response:response.read()
        except HTTPError as error:
            status=error.code;error.close()
            detail={401:'NVIDIA rejected the server API key (HTTP 401). Update the deployed NVIDIA credential and retry.',
                    403:'The server NVIDIA key cannot access the configured model (HTTP 403).',
                    429:'NVIDIA request quota is temporarily exhausted (HTTP 429). Try again later.'}.get(status,f'NVIDIA connection check failed (HTTP {status}). Try again later.')
            if status in (401,403):_cache[identity]=(time.monotonic()+30,detail)
            raise RuntimeError(detail) from None
        except (URLError,TimeoutError,OSError):
            raise RuntimeError('Could not verify the NVIDIA connection. No transcription was started; try again shortly.') from None
        _cache[identity]=(time.monotonic()+300,None)
