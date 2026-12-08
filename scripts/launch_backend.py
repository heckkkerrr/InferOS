"""Launch the verified binary in the foreground. Ctrl+C stops the server."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", type=Path)
    parser.add_argument("--model", type=Path, default=Path("models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"))
    parser.add_argument("--alias", default="Qwen3-4B-Instruct-2507")
    parser.add_argument("--ctx", type=int, default=4096)
    parser.add_argument("--layers", type=int, default=99)
    args = parser.parse_args()
    bundled = Path.home() / "AppData/Local/Programs/Ollama/lib/ollama/llama-server.exe"
    exe = Path(args.exe or shutil.which("llama-server") or bundled).resolve()
    if not exe.is_file() or not args.model.is_file():
        parser.error("Supply a readable --exe and GGUF --model")
    with args.model.open("rb") as source:
        if source.read(4) != b"GGUF":
            parser.error("Invalid GGUF file header")
    env = os.environ.copy()
    plugin = exe.parent / "cuda_v12/ggml-cuda.dll"
    if plugin.is_file():
        env["GGML_BACKEND_PATH"] = str(plugin)
        env["PATH"] = os.pathsep.join([str(plugin.parent), str(exe.parent), env["PATH"]])
    help_text = subprocess.check_output([exe, "--help"], env=env, text=True, errors="replace")
    flags = ["--model", "--ctx-size", "--gpu-layers", "--host", "--port", "--parallel", "--alias"]
    if any(flag not in help_text for flag in flags):
        parser.error("Installed build lacks required server flags")
    subprocess.run([exe, "--version"], env=env, check=True)
    if args.layers:
        devices = subprocess.check_output([exe, "--list-devices"], env=env, text=True, errors="replace")
        if "CUDA" not in devices:
            parser.error("CUDA device unavailable. Use --layers 0 for an explicit CPU run")
    command = [exe, "--model", args.model.resolve(), "--host", "127.0.0.1", "--port", "8081",
               "--parallel", "1", "--ctx-size", str(args.ctx), "--gpu-layers", str(args.layers),
               "--alias", args.alias]
    # Disable request-content logs when the build supports the option.
    if "--log-verbosity" in help_text:
        command.extend(["--log-verbosity", "2"])
    raise SystemExit(subprocess.call(command, env=env))


if __name__ == "__main__":
    main()
