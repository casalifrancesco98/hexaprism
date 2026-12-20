"""Optional input downloads for replication. Pin by content, do not overwrite existing files."""

from pathlib import Path
import sys, urllib.request, shutil, tempfile
from sample import URL, DIGEST, sha


def fetch(path):
    path.mkdir(parents=True, exist_ok=True)
    inputs = {
        "it.csv": (URL, DIGEST),
        "q15.gguf": (
            "https://registry.ollama.ai/v2/library/qwen2.5/blobs/sha256:183715c435899236895da3869489cc30ac241476b4971a20285b1a462818a5b4",
            "183715c435899236895da3869489cc30ac241476b4971a20285b1a462818a5b4",
        ),
        "q05.gguf": (
            "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf",
            "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db",
        ),
        "smol.gguf": (
            "https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF/resolve/main/smollm2-360m-instruct-q8_0.gguf",
            "48ab3034d0dd401fbc721eb1df3217902fee7dab9078992d66431f09b7750201",
        ),
    }
    for name, (url, digest) in inputs.items():
        dest = path / name
        if not dest.exists():
            print("Downloading", name, flush=True)
            with tempfile.TemporaryDirectory(dir=path) as folder:
                part = Path(folder) / "data"
                with urllib.request.urlopen(url, timeout=180) as r, part.open("xb") as f:
                    shutil.copyfileobj(r, f)
                if sha(part) != digest:
                    raise ValueError("Unexpected download hash for " + name)
                if dest.exists():
                    raise FileExistsError(name)
                part.rename(dest)
        if sha(dest) != digest:
            raise ValueError("Existing file hash mismatch for " + name)
        print("Verified", name, flush=True)


if __name__ == "__main__":
    fetch(Path(sys.argv[1]))
