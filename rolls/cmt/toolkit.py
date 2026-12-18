"""Expose a module's lib64 toolkit through the prefix layout expected by cumm 0.7."""
from functools import lru_cache
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory


def link_toolkit(root, prefix):
    for file in ('bin/nvcc', 'targets/x86_64-linux/include/cuda.h', 'lib64/libcudart.so',
                 'lib64/libcudadevrt.a'):
        if not (root/file).is_file():
            raise FileNotFoundError(root/file)
    for name in ('bin', 'include', 'lib64', 'targets', 'nvvm'):
        if (root/name).is_dir():
            (prefix/name).symlink_to(root/name, target_is_directory=True)
    (prefix/'lib').symlink_to(root/'lib64', target_is_directory=True)


@lru_cache(maxsize=1)
def configure_toolkit():
    """Keep job-local links alive until the process exits, before importing spconv."""
    home = os.environ.get('CUDA_HOME')
    if not home or os.name != 'posix':
        return None
    root = Path(home).resolve()
    if (root/'lib/libcudart.so').is_file() or not (root/'lib64/libcudart.so').is_file():
        return None
    directory = TemporaryDirectory(prefix='cmt-cuda-')
    prefix = Path(directory.name)
    link_toolkit(root, prefix)
    os.environ['PATH'] = str(prefix/'bin')+os.pathsep+os.environ['PATH']
    if shutil.which('nvcc') != str(prefix/'bin/nvcc'):
        raise RuntimeError('CUDA compiler shadowed on PATH')
    return directory


def check_toolkit():
    prefix = configure_toolkit()
    if prefix is None:
        return
    from cumm.common import _get_cuda_include_lib
    includes, lib = _get_cuda_include_lib()
    home = Path(os.environ['CUDA_HOME'])
    if not ((Path(lib)/'libcudart.so').samefile(home/'lib64/libcudart.so') and
            any((Path(p)/'cuda.h').samefile(home/'include/cuda.h') for p in includes)):
        raise RuntimeError('cumm found a different CUDA toolkit')
    print('cumm toolkit', Path(includes[0]).resolve(), Path(lib).resolve(), flush=True)
