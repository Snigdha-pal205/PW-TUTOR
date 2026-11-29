"""Exercise deploy-time IAM retry behavior with no cloud account or real delays."""
from pathlib import Path
import subprocess
import unittest
import os
import tempfile
import sys
import json
ROOT=Path(__file__).resolve().parent

class CloudRetryTests(unittest.TestCase):
    def shell(self,body):
        return subprocess.run(['bash','-c','set -euo pipefail; source scripts/google-cloud-retry.sh; '+body],cwd=ROOT,text=True,capture_output=True)
    def test_new_account_visibility_recovers_and_preserves_stdout(self):
        result=self.shell('''
count=0
sleep(){ :; }
operation(){ count=$((count+1)); if (( count<3 )); then echo 'Service account does not exist.' >&2; return 1; fi; echo ready; }
pw_retry_iam operation
printf 'attempts=%s' "$count"
''')
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(result.stdout,'ready\nattempts=3')
        self.assertIn('Retrying in 2 seconds',result.stderr)
        self.assertIn('Retrying in 4 seconds',result.stderr)
    def test_permanent_permission_error_is_not_retried(self):
        result=self.shell('''
sleep(){ echo SHOULD_NOT_SLEEP; }
operation(){ echo 'PERMISSION_DENIED: user cannot modify IAM' >&2; return 7; }
pw_retry_iam operation
''')
        self.assertEqual(result.returncode,7)
        self.assertNotIn('Retrying',result.stderr)
        self.assertNotIn('SHOULD_NOT_SLEEP',result.stdout)
    def test_retries_stop_after_eight_attempts(self):
        result=self.shell('''
sleep(){ :; }
operation(){ echo 'NOT_FOUND: account missing' >&2; return 3; }
pw_retry_iam operation
''')
        self.assertEqual(result.returncode,3)
        self.assertEqual(result.stderr.count('NOT_FOUND: account missing'),8)
        self.assertEqual(result.stderr.count('Retrying'),7)

class RedeployTests(unittest.TestCase):
    def deployment(self, accepted):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); log=root/'calls'
            service={'spec':{'template':{'spec':{'containers':[{'env':[{'name':'NVIDIA_API_KEY','valueFrom':{'secretKeyRef':{'name':'pw-tutor-nvidia','key':'3'}}}]}]}}}}
            fake=root/'gcloud'
            fake.write_text('#!'+sys.executable+'\n'+                "import sys,json,os\nargs=sys.argv[1:]\nwith open(os.environ['PW_TEST_LOG'],'a') as f:f.write(json.dumps(args)+'\\n')\n"+                "if args[:3]==['config','get-value','project']:print('test-project')\n"+                "elif args[:3]==['run','services','describe']:print("+repr(json.dumps(service))+" if '--format=json' in args else 'https://same.run.app')\n"+                "elif args[:3]==['secrets','versions','describe']:print('projects/test/secrets/pw-tutor-nvidia/versions/3')\n"+                "elif args[:3]==['secrets','versions','access']:print('synthetic-test-key')\n")
            fake.chmod(0o755)
            python=root/'python3'
            python.write_text('#!'+sys.executable+'\n'+                "import sys,os\nif len(sys.argv)>1 and sys.argv[1].endswith('check-nvidia-key.py'):\n sys.stdin.read(); sys.exit("+str(0 if accepted else 1)+")\nos.execv("+repr(sys.executable)+",["+repr(sys.executable)+"]+sys.argv[1:])\n")
            python.chmod(0o755)
            result=subprocess.run(['bash','scripts/redeploy-google-cloud.sh'],cwd=ROOT,
                env={**os.environ,'PATH':temp+os.pathsep+os.environ['PATH'],'PW_TEST_LOG':str(log)},text=True,capture_output=True)
            return result,[json.loads(line) for line in log.read_text().splitlines()]
    def test_rejected_deployed_secret_prevents_build_and_rollout(self):
        result,calls=self.deployment(False)
        self.assertNotEqual(result.returncode,0)
        self.assertFalse(any(c[0]=='builds' or c[:3]==['run','services','update'] for c in calls))
    def test_update_reuses_verified_version_and_existing_service(self):
        result,calls=self.deployment(True)
        self.assertEqual(result.returncode,0,result.stderr)
        update=next(c for c in calls if c[:3]==['run','services','update'])
        self.assertEqual(update[3],'pw-tutor')
        self.assertIn('NVIDIA_API_KEY=pw-tutor-nvidia:3',update)
        self.assertNotIn('--allow-unauthenticated',update)
        self.assertIn('https://same.run.app',result.stdout)

if __name__=='__main__':unittest.main()

