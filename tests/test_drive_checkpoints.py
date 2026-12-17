import socket
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

from drive_checkpoints import RESPONSE_TIMEOUT, RETRIES, DriveCheckpoints, checksum, drive_service


class HttpError(Exception):
    """Stands in for googleapiclient.errors.HttpError."""
    def __init__(self, status, reason):
        super().__init__(f'{status} {reason}')
        self.resp = SimpleNamespace(status=status)
        self.content = ('{"error": {"errors": [{"reason": "%s"}]}}' % reason).encode()


class DriveCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / 'checkpoint_PromptCC_ViT_B_32.pth.tar'
        self.path.write_bytes(b'checkpoint contents')
        self.service = MagicMock()
        self.files = self.service.files.return_value
        self.files.get.return_value.execute.return_value = {
            'mimeType': 'application/vnd.google-apps.folder',
        }
        self.store = DriveCheckpoints('run-folder', self.service)
        self.files.list.return_value.execute.return_value = {'files': [{'id': 'previous'}]}
        self.files.get.return_value.execute.return_value = {
            'name': self.path.name, 'parents': ['run-folder'], 'trashed': False,
        }
        self.files.create.return_value.next_chunk.return_value = (None, {
            'id': 'uploaded', 'size': str(self.path.stat().st_size),
            'md5Checksum': checksum(self.path),
        })
        # No Google dependency or network access is needed for these tests.
        googleapi = ModuleType('googleapiclient')
        http = ModuleType('googleapiclient.http')
        http.MediaFileUpload = MagicMock()
        self.modules = patch.dict('sys.modules', {'googleapiclient': googleapi,
                                                  'googleapiclient.http': http})
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.sleep = patch('drive_checkpoints.time.sleep').start()
        self.addCleanup(patch.stopall)

    def test_verified_upload_deletes_only_captured_previous_id(self):
        self.store.upload(self.path)
        self.files.update.assert_called_once_with(
            fileId='uploaded', body={'name': self.path.name}, fields='id')
        self.files.delete.assert_called_once_with(fileId='previous')

    def test_checksum_failure_retains_previous_checkpoint(self):
        self.files.create.return_value.next_chunk.return_value[1]['md5Checksum'] = 'wrong'
        with self.assertRaisesRegex(RuntimeError, 'verification failed'):
            self.store.upload(self.path)
        self.files.delete.assert_not_called()
        self.files.update.assert_not_called()

    def test_upload_failure_retains_previous_checkpoint(self):
        self.files.create.return_value.next_chunk.side_effect = OSError('upload failed')
        with self.assertRaises(OSError):
            self.store.upload(self.path)
        self.assertEqual(self.files.create.return_value.next_chunk.call_count, 1)
        self.files.delete.assert_not_called()

    def test_lasting_connection_failure_stops_after_retries(self):
        chunk = self.files.create.return_value.next_chunk
        chunk.side_effect = ConnectionResetError('connection reset')
        with self.assertRaises(ConnectionResetError):
            self.store.upload(self.path)
        self.assertEqual(chunk.call_count, RETRIES + 1)
        self.files.delete.assert_not_called()

    def test_upload_continues_after_timeout(self):
        # The Colab failure: a read timed out near the end of a 2.2 GiB upload.
        chunk = self.files.create.return_value.next_chunk
        chunk.side_effect = [TimeoutError('The read operation timed out'), chunk.return_value]
        self.store.upload(self.path)
        self.assertEqual(chunk.call_count, 2)
        self.sleep.assert_called_once()
        self.files.delete.assert_called_once_with(fileId='previous')

    def test_upload_continues_after_timeout_and_rate_limit(self):
        # The second Colab failure: the request after the timeout hit the per-minute quota.
        chunk = self.files.create.return_value.next_chunk
        chunk.side_effect = [TimeoutError('The read operation timed out'), HttpError(403, 'rateLimitExceeded'),
                             HttpError(429, 'rateLimitExceeded'), HttpError(503, 'backendError'), chunk.return_value]
        self.store.upload(self.path)
        self.assertEqual([call.args[0] for call in self.sleep.call_args_list], [2, 4, 8, 16])
        self.files.delete.assert_called_once_with(fileId='previous')

    def test_permanent_drive_errors_are_not_retried(self):
        chunk = self.files.create.return_value.next_chunk
        for status, reason in ((403, 'storageQuotaExceeded'), (403, 'insufficientPermissions'), (404, 'notFound')):
            with self.subTest(reason=reason):
                chunk.reset_mock()
                chunk.side_effect = HttpError(status, reason)
                with self.assertRaises(HttpError):
                    self.store.upload(self.path)
                self.assertEqual(chunk.call_count, 1)
        self.files.delete.assert_not_called()

    def test_service_is_built_with_the_longer_timeout_only(self):
        seen = []
        discovery = ModuleType('googleapiclient.discovery')
        discovery.build = lambda *args, **kwargs: seen.append(socket.getdefaulttimeout())
        google, auth = ModuleType('google'), ModuleType('google.auth')
        google.auth = auth
        auth.default = lambda scopes: (None, None)
        before = socket.getdefaulttimeout()
        with patch.dict('sys.modules', {'google': google, 'google.auth': auth, 'googleapiclient.discovery': discovery}):
            drive_service()
        self.assertEqual(seen, [RESPONSE_TIMEOUT])
        self.assertEqual(socket.getdefaulttimeout(), before)

    def test_changed_previous_file_is_not_deleted(self):
        self.files.get.return_value.execute.return_value['parents'] = ['other-folder']
        with self.assertRaisesRegex(RuntimeError, 'automatic deletion stopped'):
            self.store.upload(self.path)
        self.files.delete.assert_not_called()

    def test_delete_failure_is_reported(self):
        self.files.delete.return_value.execute.side_effect = OSError('delete failed')
        with self.assertRaises(OSError):
            self.store.upload(self.path)

    def test_unmanaged_filename_is_rejected(self):
        with self.assertRaises(ValueError):
            self.store.files('unrelated.pth.tar')
        self.files.list.assert_not_called()


if __name__ == '__main__':
    unittest.main()
