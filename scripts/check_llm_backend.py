"""Check configured moderation backend; --connect sends one synthetic probe."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from ml.backend_check import check_backend


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--connect',action='store_true',help='Send one fixed synthetic sentence; may incur API charges.')
    parser.add_argument('--timeout',type=float,default=10,help='Socket timeout in seconds, >0 and <=30; not a wall deadline.')
    args = parser.parse_args(argv)
    report = check_backend(connect=args.connect,timeout=args.timeout)
    print(json.dumps(report,ensure_ascii=False,sort_keys=True,allow_nan=False))
    return 1 if report['status']=='failed' else 0


if __name__=='__main__':
    raise SystemExit(main())
