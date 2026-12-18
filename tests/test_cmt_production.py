from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from rolls.cmt.encoder import voxelize
from rolls.cmt.cuda import CudaDetector, voxelize_tensor
from rolls.cmt.model import SHA256
from rolls.common import read_json
from rolls.multiframe.boxes import Index
from tools.cmt_probe import compare, model_id
from tools.cmt_shards import partition
from tools.cmt_production import read_chunk, store, validate_gate


class Production(unittest.TestCase):
    def test_tensor_voxelizer(self):
        rng = np.random.default_rng(345)
        raw = rng.uniform([-55,-55,-6,0,0],[55,55,4,1,.5],(2048,5)).astype('f')
        raw[:25,:3] = .001
        raw[25,:3] = [-54,-54,-5]
        raw[26,:3] = [54,54,3]
        xyz, features = voxelize(raw)
        a, b = voxelize_tensor(torch.from_numpy(raw))
        np.testing.assert_array_equal(xyz,a.numpy())
        np.testing.assert_allclose(features,b.numpy(),atol=2e-6)

    def test_no_implicit_cpu_and_no_unverified_model(self):
        with patch('torch.cuda.is_available',return_value=False):
            with self.assertRaisesRegex(RuntimeError,'CUDA required'):
                CudaDetector('no-weights')
        good = dict(passed=True,checkpoint=SHA256,code=model_id(),checks=[{}]*3,cuda_convs=189,gpu_fps=1.)
        validate_gate(good)
        for k,v in [('passed',False),('code','wrong'),('cuda_convs',0)]:
            with self.assertRaises(ValueError):
                validate_gate(dict(good,**{k:v}))

    def test_probe_class_and_numeric_guard(self):
        a = np.zeros((3,11))
        a[:,9] = .8
        a[:,0] = np.arange(3)
        self.assertEqual(compare(a,a[::-1])['matched'],3)
        for k in (0,9,10):
            b = a.copy()
            b[0,k] += .1
            with self.assertRaises(ValueError):
                compare(a,b)

    def test_chunk_roundtrip_and_stale_guard(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)/'chunk.npz'
            store(p,raw=np.ones((5,11)),lengths=[3,2],tokens=['a','b'],key='hash')
            self.assertEqual([len(x) for x in read_chunk(p,['a','b'],'hash')],[3,2])
            with self.assertRaises(ValueError):
                read_chunk(p,['b','a'],'hash')
            with self.assertRaises(ValueError):
                read_chunk(p,['a','b'],'wrong')

    def test_metadata_preserves_chain(self):
        from tools.multiframe_fixture import create
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            create(root)
            partition(root/'v1.0-mini',root/'shards',1)
            meta = root/'shards/000'
            book = Index(meta,{'scene-0001'})
            self.assertEqual(len(book.by_scene['scene-0001']),5)
            self.assertEqual(read_json(meta.parent/'ready.json')['sources'],5)


class Toolkit(unittest.TestCase):
    def test_lib64_toolkit_lookup(self):
        import os
        import shutil
        from rolls.cmt.toolkit import configure_toolkit
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            for file in ('bin/nvcc','targets/x86_64-linux/include/cuda.h','lib64/libcudart.so',
                         'lib64/libcudadevrt.a'):
                path = root/file
                path.parent.mkdir(exist_ok=True,parents=True)
                path.touch()
            (root/'bin/nvcc').chmod(0o700)
            with patch.dict(os.environ, CUDA_HOME=str(root), TMPDIR=tmp):
                configure_toolkit.cache_clear()
                folder = configure_toolkit()
                try:
                    prefix = Path(shutil.which('nvcc')).parent.parent
                    self.assertTrue((prefix/'lib/libcudart.so').samefile(root/'lib64/libcudart.so'))
                    self.assertTrue((prefix/'targets/x86_64-linux/include/cuda.h').is_file())
                    self.assertIs(folder,configure_toolkit())
                    self.assertFalse((root/'lib').exists())
                finally:
                    configure_toolkit.cache_clear()
                    folder.cleanup()
