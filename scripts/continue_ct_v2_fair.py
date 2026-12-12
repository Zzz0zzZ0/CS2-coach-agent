"""Resume the frozen queue on Windows and audit it after training exits."""
import argparse
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

from scripts import run_ct_v2_fair as fair


def retry_write(write):
    def atomic(path, value):
        for attempt in range(11):
            try:
                return write(path, value)
            except PermissionError:
                if attempt == 10:
                    raise
                time.sleep(.1 * (attempt + 1))
    return atomic


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with patch.object(fair.scale, "atomic", retry_write(fair.scale.atomic)):
        fair.run(args.out.resolve(), False)
    subprocess.run([sys.executable, "-X", "utf8", "-u", "-m", "scripts.audit_ct_v2_fair",
                    str(args.out), str(args.out / "audit.json"), "--replay"], check=True)
