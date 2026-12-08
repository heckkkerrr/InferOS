"""Fetch or verify the pinned primary model without changing Git tracking."""
import hashlib
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

NAME = "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
REVISION = "a06e946bb6b655725eafa393f4a9745d460374c9"
SHA256 = "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"
SIZE = 2497281120
URL = f"https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/{REVISION}/{NAME}"


def verify(path: Path):
    with path.open("rb") as source:
        if source.read(4) != b"GGUF" or path.stat().st_size != SIZE:
            raise ValueError("GGUF header or size mismatch")
        source.seek(0)
        if hashlib.file_digest(source, "sha256").hexdigest() != SHA256:
            raise ValueError("GGUF SHA-256 mismatch")


def main():
    target = Path("models") / NAME
    target.parent.mkdir(exist_ok=True)
    if target.exists():
        verify(target)
    else:
        if shutil.disk_usage(target.parent).free < SIZE + 128 * 2**20:
            raise OSError("Insufficient free disk space for the primary GGUF")
        with NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False) as sink:
            partial = Path(sink.name)
        try:
            with urlopen(URL, timeout=600) as response, partial.open("wb") as output:
                shutil.copyfileobj(response, output, length=2**20)
            verify(partial)
            partial.replace(target)
        finally:
            partial.unlink(missing_ok=True)
    print(f"Verified {target}  sha256={SHA256}")


if __name__ == "__main__":
    main()
