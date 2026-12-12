import subprocess
import sys
import threading
import unittest

from eval_func.meteor.meteor import Meteor


def stopped_meteor():
    """A Meteor whose process has already exited with an error, like Java without its jar."""
    meteor = Meteor.__new__(Meteor)
    meteor.lock = threading.Lock()
    meteor.meteor_p = subprocess.Popen(
        [sys.executable, '-c', 'import sys; sys.stderr.write("Unable to access jarfile"); sys.exit(1)'],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        universal_newlines=True, bufsize=1)
    meteor.meteor_p.wait()
    return meteor


class MeteorProcessTest(unittest.TestCase):
    def test_stopped_process_reports_java_error(self):
        meteor = stopped_meteor()
        with self.assertRaisesRegex(RuntimeError, 'exit code 1.*Unable to access jarfile'):
            meteor.compute_score([['a building is built']], [['a building is built']])
        meteor.close()


if __name__ == '__main__':
    unittest.main()
