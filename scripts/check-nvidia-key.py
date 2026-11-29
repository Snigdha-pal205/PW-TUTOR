"""Normalize and verify a credential supplied on stdin; never print it in check mode."""
import argparse
import json
import sys
from urllib.request import Request,urlopen
from urllib.error import HTTPError,URLError

def normalize_key(raw):
    key=raw.strip()
    if key.startswith('NVIDIA_API_KEY='):key=key.partition('=')[2].strip()
    if len(key)>1 and key[0]==key[-1] and key[0] in ('\"',"'"):key=key[1:-1].strip()
    if not key.startswith('nvapi-') or len(key)<30 or any(c.isspace() for c in key):
        raise ValueError('Paste the complete NVIDIA key beginning nvapi-, without extra text.')
    return key

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--normalize-only',action='store_true');args=parser.parse_args()
    try:key=normalize_key(sys.stdin.read(4097))
    except ValueError as error:print(str(error),file=sys.stderr);return 1
    if args.normalize_only:
        # Caller must capture this output in a shell variable, not print it.
        sys.stdout.write(key);return 0
    data=json.dumps({'model':'nvidia/nemotron-3.5-super-vl-120b-a12b','messages':[{'role':'user','content':'Reply OK.'}],'max_tokens':64,'chat_template_kwargs':{'enable_thinking':False}}).encode()
    try:
        with urlopen(Request('https://integrate.api.nvidia.com/v1/chat/completions',data=data,headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'}),timeout=60) as response:
            response.read()
        print('NVIDIA key verified for the configured model.');return 0
    except HTTPError as error:
        print(f'NVIDIA rejected the check (HTTP {error.code}). '+('Copy the complete current key from NVIDIA or generate a new one.' if error.code==401 else 'Check model access, account quota and NVIDIA service availability.'),file=sys.stderr)
        return 1
    except (URLError,TimeoutError):print('Could not reach NVIDIA to verify the key. No cloud secret was changed.',file=sys.stderr);return 1

if __name__=='__main__':sys.exit(main())
