import asyncio
import shutil
from collections import deque
from datetime import datetime, timezone

FIELDS = ["name", "utilization.gpu", "memory.used", "memory.free", "temperature.gpu", "power.draw"]
NAMES = ["name", "util_pct", "used_mib", "free_mib", "temperature_c", "power_w"]


async def sample() -> dict:
    row = {"utc": datetime.now(timezone.utc).isoformat(), "available": False}
    binary = shutil.which("nvidia-smi")
    if binary is None:
        return row
    try:
        proc = await asyncio.create_subprocess_exec(
            binary, "-i", "0", "--query-gpu=" + ",".join(FIELDS), "--format=csv,noheader,nounits",
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        try:
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=4)
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
        if proc.returncode:
            return row
        values = stdout.decode(errors="replace").strip().split(",")
        if len(values) != len(NAMES):
            return row
        for name, value in zip(NAMES, values):
            if name == "name":
                row[name] = value.strip()
            else:
                try:
                    row[name] = float(value)
                except ValueError:
                    row[name] = None
        row["available"] = True
    except (OSError, TimeoutError, NotImplementedError):
        return row
    return row


class Monitor:
    def __init__(self, interval: float):
        self.interval = interval
        self.history: deque = deque(maxlen=300)

    async def run(self):
        while True:
            self.history.append(await sample())
            await asyncio.sleep(self.interval)
