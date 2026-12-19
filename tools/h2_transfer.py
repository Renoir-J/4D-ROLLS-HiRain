"""DTN-only immutable delivery. Uses the task-scoped rclone configuration."""
import configparser
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

if __package__:
    from .h2_manifest import COUNTS, INDEX, describe, inventory, read, require, save
else:
    from h2_manifest import COUNTS, INDEX, describe, inventory, read, require, save

FIELDS = 'id,name,parents,trashed,shared,ownedByMe,mimeType,size,md5Checksum,sha256Checksum'
FOLDER = 'application/vnd.google-apps.folder'


def folder_check(row, target):
    require(row['id'] == target['folder'] and row['mimeType'] == FOLDER
            and row['parents'] == [target['parent']] and row['shared'] is False
            and row['trashed'] is False and row['ownedByMe'] is True, 'Unexpected Drive folder')


def match(row, folder, name, spec):
    require(row['name'] == name and row['id'] and row['parents'] == [folder]
            and row['shared'] is False and row['ownedByMe'] is True and row['trashed'] is False
            and int(row['size']) == spec['size'], 'Wrong remote metadata '+name)
    hashes = [k for k in ('sha256','md5') if row.get(k+'Checksum')]
    require(hashes and all(row[k+'Checksum'].lower() == spec[k] for k in hashes),
            'Remote hash mismatch '+name)


def check_rows(rows, folder, items, complete=True):
    found = {}
    for row in rows:
        name = row['name']
        require(name in items and name not in found, 'Unexpected or duplicate Drive file')
        match(row, folder, name, items[name])
        found[name] = row
    require(len({r['id'] for r in rows}) == len(rows), 'Repeated Drive ID')
    require(not complete or set(items) == set(found), 'Incomplete Drive delivery')
    return found


class Drive:
    def __init__(self, home, target):
        self.cfg = home/'drive.conf'
        self.target = target
        self.folder = target['folder']
        self.token()
        self.refresh()

    def token(self):
        c = configparser.ConfigParser(interpolation=None)
        require(not self.cfg.is_symlink() and self.cfg.stat().st_mode & 0o077 == 0
                and self.cfg.stat().st_uid == os.getuid(), 'Unsafe config permissions')
        c.read(str(self.cfg))
        section = c['bdeliver']
        require(section['type'] == 'drive' and section['root_folder_id'] == self.folder
                and not section.get('team_drive'), 'Wrong remote')
        return json.loads(section['token'])['access_token']

    def rclone(self, *args):
        cmd = ['rclone','--config',str(self.cfg),'--retries','4','--low-level-retries','8',
               '--contimeout','30s','--timeout','120s'] + list(args)
        status = subprocess.call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        require(status == 0, 'rclone '+args[0]+' failed (exit '+str(status)+')')

    def refresh(self):
        self.rclone('lsf','bdeliver:', '--max-depth','1')

    def api(self, suffix, **params):
        url = 'https://www.googleapis.com/drive/v3/files'+suffix+'?'+urlencode(params)
        for attempt in range(8):
            req = Request(url, headers={'Authorization':'Bearer '+self.token()})
            try:
                with urlopen(req, timeout=60) as response:
                    return json.load(response)
            except HTTPError as err:
                if err.code == 401:
                    self.refresh()
                elif err.code == 403:
                    try:
                        details = json.load(err)['error']['errors']
                        reasons = {item['reason'] for item in details}
                    except (ValueError, KeyError, TypeError):
                        reasons = set()
                    if not reasons or not reasons <= {'rateLimitExceeded', 'userRateLimitExceeded'}:
                        raise RuntimeError('Drive HTTP 403 without a retryable rate limit') from None
                    print('Drive metadata rate limit, retry', attempt+1, flush=True)
                elif err.code not in (429, 500, 502, 503, 504):
                    raise RuntimeError('Drive HTTP '+str(err.code)) from None
            except (URLError, TimeoutError):
                pass
            time.sleep(2**attempt)
        raise RuntimeError('Drive read retries exhausted')

    def root(self):
        row = self.api('/'+self.folder, fields=FIELDS)
        folder_check(row,self.target)
        return row

    def rows(self):
        params = dict(q="'{}' in parents and trashed = false".format(self.folder),
                      fields='nextPageToken,incompleteSearch,files('+FIELDS+')', pageSize=1000)
        rows = []
        while True:
            page = self.api('', **params)
            require(not page.get('incompleteSearch'), 'Incomplete Drive search')
            rows.extend(page['files'])
            if not page.get('nextPageToken'):
                return rows
            params['pageToken'] = page['nextPageToken']

    def upload(self, path):
        self.root()
        self.rclone('copyto',str(path),'bdeliver:'+path.name,'--immutable','--checksum',
                    '--drive-stop-on-upload-limit','--drive-chunk-size','32M')


def transfer(base, home, drive, verify_only=False):
    out = base/'delivery'
    items = inventory(base)
    drive.root()
    found = check_rows(drive.rows(), drive.folder, items, verify_only)
    ordered = sorted(set(items)-{INDEX})+[INDEX]
    for i, name in enumerate(ordered, 1):
        require(describe(out/name) == items[name], 'Local content changed '+name)
        if name not in found:
            drive.upload(out/name)
            found = check_rows(drive.rows(), drive.folder, items, False)
            require(name in found, 'Upload not visible '+name)
        print('Verified', i, '/', len(items), name, flush=True)
    root = drive.root()
    rows = drive.rows()
    check_rows(rows, drive.folder, items)
    require(items == inventory(base), 'Index changed')
    evidence = home/'evidence'
    evidence.mkdir(exist_ok=True, mode=0o700)
    for name in items:
        if name.endswith(('.json','.jsonl','.md')):
            tmp = evidence/(name+'.tmp')
            shutil.copyfile(str(out/name), str(tmp))
            require(describe(tmp) == items[name], 'Evidence mismatch')
            tmp.replace(evidence/name)
    save(evidence/'receipt.json', dict(verified_at=int(time.time()), root=root, files=rows,
         index=items[INDEX], **COUNTS))
    print('Drive verified', len(rows), sum(v['size'] for v in items.values()), flush=True)


def main():
    home = Path.cwd()
    mode = sys.argv[1]
    target = read(home/'target.json')
    drive = Drive(home, target)
    if mode == 'probe':
        drive.root()
        print('Verified owner, parent and privacy. Existing files',len(drive.rows()))
        return
    require(mode in ('send','verify'), 'Wrong mode')
    transfer(Path(os.environ['SCRATCH'])/'h2-private/mf1218/bgt-a63a752/gpu-v1',
             home, drive, mode=='verify')


if __name__ == '__main__':
    main()
