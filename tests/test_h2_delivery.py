"""Exercise publishing and rejection paths without contacting Drive or deleting real data."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from tools import h2_bundle as bundle
from tools.cmt_production import store
from tools.h2_manifest import COUNTS, INDEX, describe, inventory, read, save
from tools.h2_transfer import FOLDER, check_rows, folder_check, transfer
from tools.h2_retire import receipt_check, check_path, owned, remove_owned, queue_snapshot
from tools.package_b_gt import CHECKPOINT, fingerprint, pack, preview


class FakeDrive:
    folder = 'target'

    def __init__(self):
        self.data = []

    def root(self):
        return dict(id=self.folder, mimeType=FOLDER, parents=['parent'], shared=False,
                    trashed=False, ownedByMe=True)

    def rows(self):
        return self.data[:]

    def upload(self, path):
        spec = describe(path)
        self.data.append(dict(name=path.name, id=str(len(self.data)), parents=[self.folder],
                         shared=False, trashed=False, ownedByMe=True, size=str(spec['size']),
                         md5Checksum=spec['md5'],sha256Checksum=spec['sha256']))


class Delivery(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.home = self.root/'home'
        self.home.mkdir()
        self.base = self.root/'gpu'
        self.out = self.base/'delivery'
        self.target = dict(folder='target',parent='parent')
        self.fake = FakeDrive()
        self.counts = patch.dict(COUNTS, scenes=1, targets=2, sources=41)
        self.counts.start()
        self.addCleanup(self.counts.stop)
        b, out = self.base, self.out
        n = 'scene-0001'
        self.cache = b/'cache'/n
        self.cache.mkdir(parents=True)
        result = b/'results'/n
        result.mkdir(parents=True)
        (b/'delivery-code').mkdir()
        for p in (b, b/'delivery-code'):
            (p/'revision.txt').write_text('a'*40)
        for key in ('data','detect','post','probe','verify','pack'):
            (b/(key+'.id')).write_text('123')
        save(b/'gate.json',dict(passed=True))
        self.tokens = [str(i) for i in range(41)]
        gt = np.full((2,128,128,15),255,np.uint8)
        gt[:,20:25,30:40,7] = 2
        store(result/'B.npz', source_tokens=self.tokens, samples=['s1','s2'], lidar=['0','40'], gt=gt)
        chunks = []
        for start in (0,40):
            t = self.tokens[start:start+40]
            path = self.cache/f'{start:04d}.npz'
            store(path, key='key', tokens=t, raw=np.ones((len(t),11)), lengths=[1]*len(t))
            chunks.append(dict(file=path.name,sha256=fingerprint(path)))
        marker = self.cache/'complete.json'
        save(marker,dict(key='key',classes=list(range(10)),sources=41,backend=bundle.BACKEND,
                         checkpoint=CHECKPOINT,chunks=chunks,seconds=5,gpu='test'))
        data = dict(backend=bundle.BACKEND,commit='a'*40,gate_sha256=fingerprint(b/'gate.json'))
        self.info = dict(**data,scene=n,targets=2,sources=41,sha256=fingerprint(result/'B.npz'),
                         counts={},seconds=3,detection_key='key',cache_sha256=fingerprint(marker))
        save(result/'summary.json',self.info)
        doc = dict(**COUNTS, **data, method='B',checks=[self.info])
        for p in (out,b/'results'):
            p.mkdir(exist_ok=True)
            save(p/'verified.json',doc)
        img = out/'renders'/(n+'.png')
        view = preview((result/'B.npz',img))
        part = pack(out,1,[(result/'B.npz',n+'/B.npz'),(result/'summary.json',n+'/summary.json'),
                         (img,n+'/preview.png')])
        save(out/'manifest.json',dict(**data,**COUNTS,verified_sha256=fingerprint(out/'verified.json'),
             records={n:dict(**view,targets=2,sha256=self.info['sha256'])},parts=[part]))

    def publish(self):
        with patch.object(bundle,'validate_gate'):
            bundle.bundle(self.base)

    def test_end_to_end_and_resume(self):
        self.publish()
        self.publish()
        files = inventory(self.base)
        with ZipFile(next(self.out.glob('CMT-L-*.zip'))) as z:
            self.assertEqual(z.namelist(), ['scene-0001/'+p for p in ('complete.json','0000.npz','0040.npz')])
        self.fake.upload(self.out/'README.md')
        transfer(self.base,self.home,self.fake)
        self.assertEqual(self.fake.data[-1]['name'], INDEX)
        transfer(self.base,self.home,self.fake,True)
        self.assertEqual(len(files), len(self.fake.data))
        self.assertEqual(receipt_check(self.home,self.target), files)
        (self.home/'evidence/README.md').write_text('changed')
        with self.assertRaises(ValueError):
            receipt_check(self.home,self.target)

    @patch('tools.h2_transfer.time.sleep')
    @patch('tools.h2_transfer.urlopen')
    def test_drive_rate_limit(self, urlopen, sleep):
        from io import BytesIO
        from urllib.error import HTTPError
        from tools.h2_transfer import Drive
        d = Drive.__new__(Drive)
        d.token = lambda: 'test'
        def forbidden(reason):
            body = '{"error":{"errors":[{"reason":"%s"}]}}' % reason
            return HTTPError('test', 403, 'Forbidden', {}, BytesIO(body.encode()))
        urlopen.side_effect = [forbidden('userRateLimitExceeded'), BytesIO(b'{"ok": true}'),
                               forbidden('insufficientFilePermissions')]
        self.assertEqual(d.api(''), {'ok':True})
        with self.assertRaisesRegex(RuntimeError, '403'):
            d.api('')
        sleep.assert_called_once_with(1)

    def test_cache_order_and_tamper(self):
        with self.assertRaises(ValueError):
            bundle.cache_scene(self.cache,self.info,self.tokens[::-1])
        (self.cache/'0040.npz').write_bytes(b'bad')
        with self.assertRaises(ValueError):
            self.publish()
        self.assertFalse((self.base/'delivery.ready.json').exists())

    def test_remote_guard(self):
        self.publish()
        items = inventory(self.base)
        self.fake.upload(self.out/'README.md')
        row = self.fake.rows()[0]
        for rows in ([],[row],[row,row]):
            with self.assertRaises(ValueError):
                check_rows(rows,'target',items)
        for key,bad in [('shared',True),('parents',['bad']),('size',0),('md5Checksum','a'),
                        ('sha256Checksum',''),('trashed',True),('ownedByMe',False)]:
            with self.assertRaises(ValueError):
                alt = dict(row,**{key:bad})
                if key == 'sha256Checksum':
                    del alt['md5Checksum']
                check_rows([alt],'target',items,False)
        with self.assertRaises(ValueError):
            folder_check(dict(self.fake.root(),shared=True),self.target)
        with self.assertRaises(ValueError):
            transfer(self.base,self.home,self.fake,True)
        self.assertFalse((self.home/'evidence/receipt.json').exists())

    @patch('tools.h2_retire.subprocess.check_output')
    def test_queue_guard(self, queue):
        queue.return_value = '5|/home/test|cleanup.sh\n8|/unrelated|other.sh\n'
        self.assertEqual(len(queue_snapshot(self.root,'5')),1)
        queue.return_value += '9|/elsewhere|process mf1218/file\n'
        with self.assertRaises(ValueError):
            queue_snapshot(self.root,'5')

    def test_cleanup_scope(self):
        root = self.root
        ref = root/'data/official-0.1'
        ref.mkdir(parents=True)
        (ref/'sample').write_text('retain')
        (root/'env').symlink_to(ref)
        with self.assertRaises(ValueError):
            check_path(root,'env/cpu')
        (root/'env').unlink()
        (root/'code').mkdir()
        (root/'code/link').symlink_to(ref)
        plan = {n:check_path(root,n) for n in owned()}
        with self.assertRaises(ValueError):
            remove_owned(root,{**plan,'data':None})
        remove_owned(root,plan)
        self.assertFalse((root/'code').exists())
        self.assertEqual((ref/'sample').read_text(),'retain')
