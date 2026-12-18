#!/bin/bash -l
# Run only after the monitor has audited writers, paths and the latest DTN receipt.
set -euo pipefail
umask 077
cd "$HOME/h2-private/mf1218-delivery"
exec 9>delivery.lock
flock -n 9
test ! -e retire.id
test ! -e evidence/cleanup.json
test -s evidence/receipt.json
module load python/3.12.13
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH="$PWD/tools"
python3 - "${1:?SHA-256 of reviewed receipt}" "${2:?reviewed queue digest}" <<'PY'
import sys
from h2_retire import *
root = Path(os.environ['SCRATCH'])/'h2-private/mf1218'
home = Path.cwd()
evidence = home/'evidence'
items = receipt_check(home, read(home/'target.json'))
require(items == inventory(root/'bgt-a63a752/gpu-v1'), 'Index mismatch')
receipt = describe(evidence/'receipt.json')
require(receipt['sha256'] == sys.argv[1], 'Changed receipt')
snapshot = queue_snapshot(root)
require(hashlib.sha256(''.join(snapshot).encode()).hexdigest() == sys.argv[2],
        'Queue changed after review')
save(evidence/'writer-review.json', dict(time=int(time.time()),idle=True,root=str(root),
     unrelated=snapshot,receipt=receipt))
PY
sbatch --parsable --export=NONE tools/h2/retire.sh >retire.id
cat retire.id
