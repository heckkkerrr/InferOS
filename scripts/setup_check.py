import json
import platform
import shutil
import subprocess
import sys

import psutil


def main():
    result = {"os": platform.platform(), "cpu": platform.processor(), "python": sys.version,
              "ram_gib": round(psutil.virtual_memory().total / 2**30, 2),
              "free_disk_gib": round(shutil.disk_usage(".").free / 2**30, 2)}
    for command in (["git", "--version"], ["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                           "--format=csv,noheader"]):
        executable = shutil.which(command[0])
        result[command[0]] = None
        if executable:
            proc = subprocess.run([executable, *command[1:]], capture_output=True, text=True, timeout=10)
            result[command[0]] = proc.stdout.strip() if not proc.returncode else f"exit {proc.returncode}"
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
