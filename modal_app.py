"""Run llmsys_hw4 commands on a Modal A100.

Every run starts from a fresh container: copy llmsys_hw4/, (optionally) swap in the
kernel from a git tag, build all CUDA kernels for sm_80, run the command, and copy
back any new files under results/ and reports/.

    modal run modal_app.py --cmd "python -m pytest -q tests/test_flash_attention.py"
    modal run modal_app.py --cmd "python -m project.benchmark_minitorch_flash --flash-only --label v1-a100 --out results/v1-a100.json" --tag v1-baseline

--tag only replaces src/flash_attention.cu with that tag's version; everything else
(benchmark script, tests) comes from the working tree.
"""

import pathlib
import subprocess

import modal

ROOT = pathlib.Path(__file__).parent
REQS = (ROOT / "llmsys_hw4/requirements.txt").read_text().split("\n")
REQS = [r for r in REQS if r.strip() and not r.startswith("#")]

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("build-essential", "clang", "git")
    .run_commands("apt-get update && apt-get install -y cuda-nsight-compute-12-8 && rm -rf /var/lib/apt/lists/*")
    .env({"PATH": "/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin",
          "HF_HOME": "/cache/hf", "PYTHONDONTWRITEBYTECODE": "1"})
    .pip_install(*REQS)
    .add_local_dir(ROOT / "llmsys_hw4", "/root/llmsys_hw4",
                   ignore=["**/__pycache__", "**/*.so", "**/workdir*", "**/.pytest_cache", "**/*.ncu-rep"])
    # tests/test_flash_attention.py imports the NumPy reference from <repo>/references/
    .add_local_dir(ROOT / "references/flash_attention_numpy", "/root/references/flash_attention_numpy",
                   ignore=["**/__pycache__", "**/*.md"])
)

app = modal.App("flash-attention-minitorch", image=image)
cache = modal.Volume.from_name("fa-hf-cache", create_if_missing=True)

KERNELS = ["combine", "softmax_kernel", "layernorm_kernel", "flash_attention"]


@app.function(gpu="A100-40GB", memory=32768, timeout=3 * 3600, volumes={"/cache": cache})
def run(cmd: str, kernel_src: str = "") -> dict:
    import shutil
    import time

    work = pathlib.Path("/tmp/repo/llmsys_hw4")
    shutil.copytree("/root/llmsys_hw4", work, dirs_exist_ok=True)
    shutil.copytree("/root/references", work.parent / "references", dirs_exist_ok=True)
    if kernel_src:
        (work / "src/flash_attention.cu").write_text(kernel_src)

    (work / "minitorch/cuda_kernels").mkdir(parents=True, exist_ok=True)
    for name in KERNELS:
        subprocess.run(["nvcc", "-O3", "-arch=sm_80", "-lineinfo", "-Xcompiler", "-fPIC", "--shared",
                        f"src/{name}.cu", "-o", f"minitorch/cuda_kernels/{name}.so"],
                       cwd=work, check=True)

    subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])
    start = time.time()
    proc = subprocess.run(["bash", "-c", cmd], cwd=work)
    cache.commit()

    files = {}
    for folder in ("results", "reports"):
        for path in (work / folder).rglob("*") if (work / folder).exists() else []:
            if path.is_file() and path.stat().st_mtime >= start:
                files[str(path.relative_to(work))] = path.read_bytes()
    return {"returncode": proc.returncode, "files": files}


@app.local_entrypoint()
def main(cmd: str, tag: str = ""):
    kernel_src = ""
    if tag:
        kernel_src = subprocess.run(["git", "show", f"{tag}:llmsys_hw4/src/flash_attention.cu"],
                                    cwd=ROOT, capture_output=True, text=True, check=True).stdout
        print(f"using src/flash_attention.cu from {tag}")
    out = run.remote(cmd, kernel_src)
    for rel, data in out["files"].items():
        dest = ROOT / "llmsys_hw4" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        print(f"saved {dest.relative_to(ROOT)}")
    if out["returncode"]:
        raise SystemExit(f"command exited with {out['returncode']}")
