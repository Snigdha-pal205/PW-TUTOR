"""Exercise deploy-time IAM retry behavior with no cloud account or real delays."""
from pathlib import Path
import subprocess
import unittest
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

if __name__=='__main__':unittest.main()
