import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np
from PIL import Image

from tools.package_b_gt import CHECKPOINT, COMMIT, fingerprint, pack, run, validate
from tools.render_b_gt import render_file


class Delivery(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root/'scene-0001'
        self.folder.mkdir()
        self.path = self.folder/'B.npz'
        self.gt = np.full((2,128,128,15),255,np.uint8)
        self.gt[:,50:80,60:72,7:10] = 2
        self.gt[:,20:50,:,7] = 0
        self.info = dict(version='v1.0-trainval',scene=self.folder.name,method='B',backend='cpu',
                         commit=COMMIT,checkpoint=CHECKPOINT,motion='off',min_free=2,reject_ratio=2.,
                         targets=2,sources=3,grid=dict(lower=[0,-25.6,-3],shape=[128,128,15],size=.4))
        self.save()

    def save(self):
        np.savez_compressed(self.path,gt=self.gt,samples=['a','b'],lidar=['l1','l2'],
                            source_tokens=['l1','middle','l2'])
        self.info['sha256'] = fingerprint(self.path)
        (self.folder/'summary.json').write_text(json.dumps(self.info))

    def test_render_and_package(self):
        ids, hist = validate(self.root,self.info,['a','b'])
        self.assertEqual(sum(hist), self.gt.size)
        self.assertEqual(len(ids),3)
        view = self.folder/'preview.png'
        self.assertEqual(render_file(self.path,view),1)
        with Image.open(view) as im:
            self.assertEqual(im.size,(1920,1010))
        part = pack(self.root,1,[(p,'scene-0001/'+p.name) for p in self.folder.iterdir()])
        with ZipFile(self.root/part['file']) as z:
            self.assertEqual(len(z.namelist()),3)
            self.assertEqual(z.read('scene-0001/B.npz'),self.path.read_bytes())

    def test_no_partial_publish(self):
        for k in ('scene','sample'):
            (self.root/(k+'.json')).write_text('[]')
        (self.root/'verified.json').write_text('{"method":"B","checks":[]}')
        with self.assertRaises(ValueError):
            run(self.root,self.root,self.root/'out',1,8)
        self.assertFalse((self.root/'out/manifest.json').exists())

    def test_detect_corrupt_archive_wrong_order_and_unknown_label(self):
        with self.assertRaises(ValueError):
            validate(self.root,self.info,['b','a'])
        self.path.write_bytes(b'broken')
        with self.assertRaises(ValueError):
            validate(self.root,self.info,['a','b'])
        self.gt[0,0,0,0]=7
        self.save()
        with self.assertRaises(ValueError):
            validate(self.root,self.info,['a','b'])
