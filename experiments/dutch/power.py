import re
import subprocess
import time

from paths import root


def note(msg):
    with (root / "progress").open("a") as f:
        print(time.strftime("%FT%TZ", time.gmtime()), msg, file=f, flush=True)


def battery():
    s = subprocess.check_output(["pmset", "-g", "batt"], text=True)
    match = re.search(r"(\d+)%", s)
    return int(match[1]) if match else 100, "AC Power" in s
