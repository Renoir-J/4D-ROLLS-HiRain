"""Retire only an audited list of task-owned scratch entries after verified delivery."""
import hashlib
import os
from pathlib import Path
import shutil
import stat
import subprocess
import time

if __package__:
    from .h2_manifest import INDEX, coverage, describe, inventory, read, require, save
    from .h2_transfer import check_rows, folder_check
else:
    from h2_manifest import INDEX, coverage, describe, inventory, read, require, save
    from h2_transfer import check_rows, folder_check


def receipt_check(home, target):
    evidence = home/'evidence'
    receipt = read(evidence/'receipt.json')
    folder_check(receipt['root'], target)
    index = read(evidence/INDEX)
    coverage(evidence, index)
    items = dict(index['files'])
    items[INDEX] = describe(evidence/INDEX)
    require(receipt['index'] == items[INDEX], 'Wrong receipt')
    check_rows(receipt['files'], target['folder'], items)
    for name in items:
        if name.endswith(('.json','.jsonl','.md')):
            require(describe(evidence/name) == items[name], 'Missing evidence '+name)
    require(0 <= time.time()-receipt['verified_at'] < 7200, 'Repeat DTN verification')
    return items


def owned():
    entries = ['data/download.done', 'data/downloads/lidarseg.tar.bz2', 'env/cpu',
               'code', 'code-ba6cb2b', 'jobs/data-job.sh', 'jobs/probe.sh',
               'jobs/update-h2.tar.gz', 'logs/setup-5525963.log', 'logs/setup-tests.log',
               'logs/data-5526069.log', 'data/nuscenes/v1.0-trainval', 'data/nuscenes/sweeps/LIDAR_TOP']
    for sensor in ('LIDAR_TOP','RADAR_BACK_LEFT','RADAR_BACK_RIGHT','RADAR_FRONT',
                   'RADAR_FRONT_LEFT','RADAR_FRONT_RIGHT'):
        entries.append('data/nuscenes/samples/'+sensor)
    stems = ['v1.0-trainval_meta'] + [f'v1.0-trainval{i:02d}_blobs_{s}'
             for i in range(1,11) for s in ('lidar','radar')]
    for stem in stems:
        entries += ['data/downloads/'+stem+ext for ext in ('.tgz','.ranges')]
        entries.append('data/nuscenes/'+stem+'.tgz.verified')
    for name in ('check.id','code.tar','full.id','full.sh','lidar_voxel0075_epoch20.pth',
                 'lidarseg','logs','prep.id','prepare.sh','results','src','traverse.so',
                 'verify.sh','gpu-v1'):
        entries.append('bgt-a63a752/'+name)
    return entries


def check_path(root, name):
    require(name in owned() and root.is_absolute() and root.resolve(strict=True) == root,
            'Outside task scope')
    path = root
    for part in ('', *Path(name).parts):
        path = path/part
        try:
            st = path.lstat()
        except FileNotFoundError:
            return None
        require(st.st_uid == os.getuid() and st.st_dev == root.stat().st_dev
                and not stat.S_ISLNK(st.st_mode)
                and (stat.S_ISREG(st.st_mode) or stat.S_ISDIR(st.st_mode)), 'Unsafe '+name)
    return [st.st_dev, st.st_ino, st.st_mode]


def remove_owned(root, plan):
    require(shutil.rmtree.avoids_symlink_attacks, 'Unsafe platform')
    require(set(plan) == set(owned()), 'Changed cleanup scope')
    for name in owned():
        require(check_path(root, name) == plan[name], 'Changed before cleanup '+name)
    for name in owned():
        if plan[name] is None:
            continue
        require(check_path(root, name) == plan[name], 'Changed during cleanup '+name)
        path = root/name
        if stat.S_ISDIR(plan[name][2]):
            shutil.rmtree(path)
        else:
            path.unlink()
    require(all(check_path(root, name) is None for name in owned()), 'Incomplete cleanup')


def queue_snapshot(root, current=None):
    # Only explicitly reviewed, unchanged jobs may coexist with cleanup.
    rows = subprocess.check_output(['squeue','--me','-h','-o','%i|%Z|%o'],text=True).splitlines()
    seen = set()
    for row in rows:
        job, cwd, cmd = row.split('|',2)
        if current and job == current:
            continue
        require(cwd.startswith('/') and cmd and str(root) not in row and 'mf1218' not in row
                and 'bgt-a63a752' not in row and not Path(cwd).is_relative_to(root),
                'Active or unclassified job '+job)
        seen.add(hashlib.sha256(row.encode()).hexdigest())
    if current:
        require(any(row.startswith(current+'|') for row in rows), 'Missing cleanup allocation')
    return sorted(seen)


def idle(root, review):
    require(set(queue_snapshot(root, os.environ['SLURM_JOB_ID'])) <= set(review['unrelated']),
            'New jobs since writer review')


def main():
    home = Path.home()/'h2-private/mf1218-delivery'
    scratch = Path(os.environ['SCRATCH'])
    root = scratch/'h2-private/mf1218'
    require(Path.cwd() == home.resolve() and scratch == Path('/u/scratch')/os.environ['USER'][0]/os.environ['USER']
            and not home.is_relative_to(scratch), 'Unexpected working directory')
    base = root/'bgt-a63a752/gpu-v1'
    evidence = home/'evidence'
    require(not (evidence/'cleanup.json').exists(), 'Already retired')
    items = receipt_check(home,read(home/'target.json'))
    review = read(evidence/'writer-review.json')
    require(review['idle'] is True and review['receipt'] == describe(evidence/'receipt.json')
            and review['root'] == str(root) and 0 <= time.time()-review['time'] < 7200,
            'Missing fresh writer inspection')
    idle(root, review)
    require(inventory(base) == items, 'Changed delivery')
    for name, spec in items.items():
        require(describe(base/'delivery'/name) == spec, 'Changed local file '+name)
    cfg = read(evidence/'run-config.json')
    expected = set()
    for name, job in cfg['jobs'].items():
        require(job.isdigit() and (base/(name+'.id')).read_text().strip() == job, 'Job mismatch')
        if name in ('detect','post'):
            expected.update(f'{job}_{i}' for i in range(85))
        else:
            expected.add(job)
    lines = subprocess.check_output(['sacct','-Xn','-P','-j',','.join(cfg['jobs'].values()),
                                     '-o','JobID%50,State,ExitCode'], text=True).splitlines()
    require(set(lines) == {i+'|COMPLETED|0:0' for i in expected}, 'Check job completion')
    ref = root/'data/official-0.1/complete'
    require(ref.is_file() and not ref.is_symlink(), 'Check reference data')
    protected = describe(ref)
    plan = {n:check_path(root,n) for n in owned()}
    save(evidence/'cleanup-plan.json',dict(paths=plan,jobs=lines,reference=protected))
    idle(root, review)
    receipt_check(home,read(home/'target.json'))
    remove_owned(root,plan)
    require(describe(ref) == protected, 'Reference changed')
    save(evidence/'cleanup.json',dict(time=int(time.time()),job=os.environ['SLURM_JOB_ID'],
         removed=[n for n in owned() if plan[n]], reference=protected, index=items[INDEX]))
    print('Retired designated scratch entries, reference retained')


if __name__ == '__main__':
    main()
