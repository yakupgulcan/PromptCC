"""Verified checkpoint uploads with permanent replacement in one Drive folder."""
import hashlib
import re
from pathlib import Path
import time
import uuid

BS = chr(92)  # backslash, for escaping Drive query strings
# Colab shares one Drive API quota among its users; rate-limit errors are retried with
# exponential backoff (up to a few minutes) instead of stopping the run.
RETRIES = 8
# The Google client waits 60 s for a response by default. Drive has needed longer to answer
# the last chunk of a 2.2 GiB checkpoint.
RESPONSE_TIMEOUT = 300


def is_temporary(error):
    """Connection failures, server errors and rate limits; not full storage or missing access."""
    import http.client
    import ssl
    if isinstance(error, (TimeoutError, ConnectionError, ssl.SSLError, http.client.HTTPException)):
        return True
    try:
        from httplib2 import HttpLib2Error
        if isinstance(error, HttpLib2Error):
            return True
    except ImportError:
        pass
    # googleapiclient.errors.HttpError carries the response and its JSON body.
    status = getattr(getattr(error, 'resp', None), 'status', None)
    if status is None:
        return False
    status = int(status)
    # Drive reports rate limits as 403 with the reason rateLimitExceeded or userRateLimitExceeded.
    return status == 429 or status >= 500 or (status == 403 and b'ratelimitexceeded' in error.content.lower())


def next_chunk(transfer):
    """transfer.next_chunk with retries after temporary failures (about 4 minutes in total).

    The Google client's own num_retries is not used: it skips connection failures and the
    request that asks Drive where an interrupted upload stopped. Calling next_chunk again
    makes that request and continues from the last chunk Drive confirmed.
    """
    failures = 0
    while True:
        try:
            return transfer.next_chunk()
        except Exception as error:
            if not is_temporary(error) or failures == RETRIES:
                raise
            failures += 1
            wait = min(2 ** failures, 60)
            print(f'\nDrive transfer interrupted ({type(error).__name__}: {error}); '
                  f'retry {failures}/{RETRIES} in {wait} s', flush=True)
            time.sleep(wait)


def drive_service():
    import socket
    import google.auth
    from googleapiclient.discovery import build
    credentials, _ = google.auth.default(scopes=['https://www.googleapis.com/auth/drive'])
    # The client takes its timeout from the socket default while it is built.
    previous = socket.getdefaulttimeout()
    socket.setdefaulttimeout(RESPONSE_TIMEOUT)
    try:
        return build('drive', 'v3', credentials=credentials, cache_discovery=False)
    finally:
        socket.setdefaulttimeout(previous)


def checksum(path):
    digest = hashlib.md5()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


class DriveCheckpoints:
    def __init__(self, folder_id, service=None):
        self.folder_id = folder_id
        self.service = service if service is not None else drive_service()
        folder = self.service.files().get(fileId=folder_id, fields='id,mimeType,trashed').execute(num_retries=RETRIES)
        if folder['mimeType'] != 'application/vnd.google-apps.folder' or folder.get('trashed'):
            raise ValueError('Checkpoint destination must be an active Drive folder.')

    def files(self, name):
        if not re.fullmatch(r'(BEST_)?checkpoint_[A-Za-z0-9_]+\.pth\.tar', name):
            raise ValueError('Only PromptCC latest/best checkpoint filenames are managed.')
        result, token = [], None
        while True:
            response = self.service.files().list(
                q=f"'{self.folder_id}' in parents and name = '{name}' and trashed = false",
                fields='nextPageToken,files(id,name,size,md5Checksum,parents)',
                pageToken=token, pageSize=100).execute(num_retries=RETRIES)
            result.extend(response.get('files', []))
            token = response.get('nextPageToken')
            if not token:
                return result

    def upload(self, path):
        from googleapiclient.http import MediaFileUpload
        path = Path(path)
        previous = self.files(path.name)
        print(f'Uploading checkpoint to Drive: {path.name} ({path.stat().st_size / 1024**3:.2f} GiB)', flush=True)
        request = self.service.files().create(
            body={'name': path.name + '.upload-' + uuid.uuid4().hex,
                  'parents': [self.folder_id]},
            media_body=MediaFileUpload(str(path), resumable=True, chunksize=64 * 1024 * 1024),
            fields='id,size,md5Checksum')
        uploaded = None
        while uploaded is None:
            status, uploaded = next_chunk(request)
            if status is not None:
                print(f'\rDrive upload {path.name}: {status.progress():.0%}', end='', flush=True)
        print(f'\rVerifying Drive checkpoint: {path.name}', flush=True)
        if int(uploaded.get('size', -1)) != path.stat().st_size or uploaded.get('md5Checksum') != checksum(path):
            raise RuntimeError('Drive upload verification failed; previous checkpoints were retained.')
        self.service.files().update(fileId=uploaded['id'], body={'name': path.name}, fields='id').execute(num_retries=RETRIES)
        for old in previous:
            current = self.service.files().get(fileId=old['id'], fields='name,parents,trashed').execute(num_retries=RETRIES)
            if current['name'] != path.name or self.folder_id not in current.get('parents', []) or current.get('trashed'):
                raise RuntimeError('Previous checkpoint changed; automatic deletion stopped.')
            # Delete only the captured previous checkpoint IDs, after verifying the new upload.
            self.service.files().delete(fileId=old['id']).execute(num_retries=RETRIES)
        print(f'Drive checkpoint saved: {path.name}', flush=True)

    def download(self, name, destination):
        from googleapiclient.http import MediaIoBaseDownload
        matches = self.files(name)
        if len(matches) != 1:
            raise RuntimeError(f'Expected one {name} in the checkpoint folder; found {len(matches)}.')
        item = matches[0]
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + '.download')
        try:
            with temporary.open('wb') as stream:
                transfer = MediaIoBaseDownload(stream, self.service.files().get_media(fileId=item['id']),
                                              chunksize=64 * 1024 * 1024)
                done = False
                while not done:
                    _, done = next_chunk(transfer)
            if temporary.stat().st_size != int(item['size']) or checksum(temporary) != item['md5Checksum']:
                raise RuntimeError('Downloaded checkpoint failed verification.')
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def resolve_folder(service, path, wait_seconds=0):
    """Drive folder ID for an existing path under /content/drive/MyDrive.

    Folders are created through the mounted drive, never here: creating one through the
    API while the mount is still syncing its own copy leaves two folders with the same name.
    wait_seconds allows for that sync delay.
    """
    import time
    deadline = time.monotonic() + wait_seconds
    while True:
        folder_id = 'root'
        for part in Path(path).relative_to('/content/drive/MyDrive').parts:
            escaped = part.replace(BS, BS + BS).replace("'", BS + "'")
            matches = service.files().list(
                q=f"'{folder_id}' in parents and name = '{escaped}' and "
                  "mimeType = 'application/vnd.google-apps.folder' and trashed = false",
                fields='files(id)', pageSize=100).execute(num_retries=RETRIES).get('files', [])
            if len(matches) > 1:
                raise RuntimeError(f'Multiple Drive folders named {part}; use a unique path.')
            folder_id = matches[0]['id'] if matches else None
            if folder_id is None:
                break
        if folder_id is not None:
            return folder_id
        if time.monotonic() >= deadline:
            raise FileNotFoundError(f'Drive folder not found: {path}')
        time.sleep(3)
