"""Run this repository's code as a private Kaggle Notebook, and submit it.

A development tool (not part of the package). The data already lives on Kaggle, so the code
goes there instead of the data coming here.

  uv run python scripts/kaggle_job.py build  train-exp000   # write kaggle_jobs/<job>/ only
  uv run python scripts/kaggle_job.py push   train-exp000   # build + push (runs on Kaggle)
  uv run python scripts/kaggle_job.py status train-exp000
  uv run python scripts/kaggle_job.py output train-exp000   # download the small files only
  uv run python scripts/kaggle_job.py submit submit-exp000 --yes   # submit the last pushed version
  uv run python scripts/kaggle_job.py upload-model exp001   # outputs/<exp>/model.npz -> private dataset
  uv run python scripts/kaggle_job.py upload-cache <files>  # derived data for CPU jobs -> private dataset

How it works:
- src/, configs/ and pyproject.toml are packed into a tar.gz that is embedded in run.py.
  On Kaggle it is unpacked to /tmp and the job's commands run with PYTHONPATH=src.
- Notebooks are always private. Submission notebooks are CPU only and without internet (as the
  competition requires); a training or probe job may set `gpu` / `internet` (GPU quota: ask).
- The work folder kaggle_jobs/<job>/ holds your Kaggle user name, so it is git-ignored.
- `output` only downloads logs and small text files; `--models` adds the ONNX models a job
  trained (our own weights, never data or features).
- `submit` refuses to run without --yes: submitting is a decision for a human.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
JOBS_ROOT = REPO_ROOT / "kaggle_jobs"
PAYLOAD_PATHS = ["src", "configs", "pyproject.toml"]
COMPETITION = "birdclef-2026"
SMALL_FILES = r".*\.(log|txt|json|csv)$"
MODEL_FILES = r".*\.(log|txt|json|csv|onnx)$"
CLI = ["python", "-m", "birdclef.cli"]  # as run on Kaggle


@dataclass
class Job:
    description: str
    commands: list[list[str]]
    input_jobs: list[str] = field(default_factory=list)  # other jobs whose output is mounted
    submission: bool = False  # writes /kaggle/working/submission.csv
    timeout_sec: int = 3600
    model_sources: list[str] = field(default_factory=list)  # Kaggle Models mounted as input
    datasets: list[str] = field(default_factory=list)  # your private datasets (slugs) as input
    wheels: list[str] = field(default_factory=list)  # pip packages installed from WHEELS_DATASET
    gpu: bool = False  # only for training / probes; uses the free GPU quota (ask first)
    internet: bool = False  # e.g. pretrained weights; never for submission notebooks


def _exp_jobs(exp: str, name: str) -> dict[str, Job]:
    return {
        f"train-{exp}": Job(
            description=f"Preprocess and fit the final {exp} model on Kaggle (no CV)",
            # Kaggle's 4 CPUs are slow: preprocessing alone took 47 min for exp000.
            timeout_sec=4 * 3600,
            commands=[
                [*CLI, "preprocess", "--paths", "kaggle", "--exp", exp, "--n-jobs", "4"],
                [*CLI, "train", "--paths", "kaggle", "--exp", exp, "--no-cv"],
                # The feature cache is derived data and large; keep only the model.
                ["rm", "-rf", "/kaggle/working/processed"],
            ],
        ),
        f"submit-{exp}": Job(
            description=f"Submission notebook for {exp} (model from train-{exp})",
            input_jobs=[f"train-{exp}"],
            submission=True,
            commands=[["SUBMIT", exp, name]],
        ),
    }


PERCH_V2_CPU = "google/bird-vocalization-classifier/tensorFlow2/perch_v2_cpu/1"
PERCH_ONNX_DATASET = "birdclef-perch-v2-onnx"  # perch_v2.onnx + labels.csv, see README
# Wheels for packages missing from Kaggle's image (no internet when submitting):
# onnxruntime 1.32.0 and its dependencies for python 3.13, linux x86_64, from PyPI.
WHEELS_DATASET = "birdclef-wheels"
# Derived data for CPU jobs on Kaggle (private; `upload-cache`): the Perch feature caches,
# the fold files and the exp004 fold teachers' predictions on the unlabeled soundscapes.
CACHE_DATASET = "birdclef-perch-cache"

# Perch features via ONNX Runtime on Kaggle's CPUs: real soundscapes, through the package.
PROBE_ONNX = r"""
import time
from pathlib import Path
import onnxruntime
from birdclef.config import load_config
from birdclef.features import build_extractor
from birdclef.predict import _featurize
from birdclef.preprocess import extractor_context, map_files

print("onnxruntime", onnxruntime.__version__)
cfg = load_config("exp001", paths="kaggle")
t = time.time()
print("model dir", cfg.perch_model_dir, f"found in {time.time() - t:.1f}s")
model = build_extractor(cfg["features"], cfg.sample_rate, **extractor_context(cfg))
files = sorted(str(p) for p in cfg.data_path("train_soundscapes_dir").glob("*.ogg"))[:40]
init = (cfg["features"], cfg.sample_rate, cfg.segment_sec, True)
t = time.time()
feats = map_files(_featurize, files, init, 3, model)
sec, n = time.time() - t, sum(len(f) for f in feats)
print(f"{len(files)} files, {n} windows in {sec:.0f}s: {sec / n * 1000:.0f} ms per window, "
      f"~{sec / len(files) * 600 / 60:.0f} min for 600 files")
"""

# Checks that Perch v2 loads in Kaggle's image and times it on the 4 CPUs (random input).
PROBE_PERCH = r"""
import os, sys, time
from pathlib import Path
import numpy as np
try:
    import tensorflow as tf
except ImportError as e:
    sys.exit(f"tensorflow not importable: {e}")
print("tensorflow", tf.__version__, "| cpus", os.cpu_count())
model_dir = next(Path("/kaggle/input").rglob("saved_model.pb")).parent
print("model", model_dir)
t = time.time()
f = tf.saved_model.load(str(model_dir)).signatures["serving_default"]
print(f"loaded in {time.time() - t:.1f}s")
for bs in (1, 12, 32, 64):
    x = np.random.uniform(-0.3, 0.3, (bs, 160000)).astype(np.float32)
    out = f(inputs=x)
    t, n = time.time(), 0
    while time.time() - t < 30:
        f(inputs=x)
        n += bs
    print(f"batch {bs}: {(time.time() - t) / n * 1000:.1f} ms per 5 s window")
print({k: tuple(v.shape) for k, v in out.items()})
"""


PERCH_V2_GPU = "google/bird-vocalization-classifier/tensorFlow2/perch_v2/2"

# GPU probe, part 1: Perch v2 (TensorFlow) on the GPU, and how fast 4 CPUs decode train_audio.
PROBE_GPU_PERCH = r"""
import os, subprocess, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"],
                     capture_output=True, text=True).stdout)
import tensorflow as tf
gpus = tf.config.list_physical_devices("GPU")
for g in gpus:
    tf.config.experimental.set_memory_growth(g, True)
print("tensorflow", tf.__version__, "| gpus", gpus, "| cpus", os.cpu_count())
model_dir = next(p.parent for p in Path("/kaggle/input").rglob("saved_model.pb") if "cpu" not in str(p))
print("model", model_dir)
t = time.time()
f = tf.saved_model.load(str(model_dir)).signatures["serving_default"]
print(f"loaded in {time.time() - t:.1f}s")
for bs in (32, 128, 256):
    x = np.random.uniform(-0.3, 0.3, (bs, 160000)).astype(np.float32)
    out = f(inputs=x)
    t, n = time.time(), 0
    while time.time() - t < 20:
        f(inputs=x)["embedding"].numpy()
        n += bs
    print(f"perch gpu batch {bs}: {(time.time() - t) / n * 1000:.2f} ms per 5 s window")
print({k: tuple(v.shape) for k, v in out.items()})

from birdclef.config import load_config
from birdclef.dataio.audio import read_audio
cfg = load_config("exp000", paths="kaggle")
files = sorted(str(p) for p in cfg.data_path("train_audio_dir").rglob("*.ogg"))
sample = files[:: max(1, len(files) // 200)][:200]
def load(p):
    w = read_audio(p, 32000)
    return len(w) / 32000
t = time.time()
with Pool(4) as pool:
    secs = pool.map(load, sample)
dt = time.time() - t
print(f"decode: {len(sample)} files ({sum(secs) / 60:.0f} min of audio) in {dt:.1f}s with 4 procs "
      f"-> ~{dt / len(sample) * len(files) / 60:.0f} min for all {len(files)} train_audio files")
"""

# GPU probe, part 2: one training step of candidate CNNs on log-mel (PyTorch, timm, AMP).
PROBE_GPU_CNN = r"""
import time, importlib.util, subprocess, sys
if importlib.util.find_spec("timm") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm"], check=True)
import torch, timm, torchaudio
print("torch", torch.__version__, "| timm", timm.__version__, "| cuda", torch.cuda.get_device_name(0))
dev = "cuda"
mel = torchaudio.transforms.MelSpectrogram(32000, n_fft=2048, hop_length=320, n_mels=128,
                                           f_min=50, f_max=14000).to(dev)
for name in ("efficientnet_b0", "tf_efficientnetv2_s", "eca_nfnet_l0"):
    for bs in (64,):
        model = timm.create_model(name, pretrained=True, in_chans=1, num_classes=234 + 1536).to(dev)
        opt = torch.optim.AdamW(model.parameters(), 1e-3)
        scaler = torch.amp.GradScaler()
        x = torch.randn(bs, 160000, device=dev) * 0.1
        y = torch.rand(bs, 234 + 1536, device=dev)
        def step():
            with torch.autocast("cuda", dtype=torch.float16):
                spec = (mel(x) + 1e-6).log()[:, None]
                loss = torch.nn.functional.mse_loss(model(spec).float(), y)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        for _ in range(5):
            step()
        torch.cuda.synchronize(); t = time.time()
        for _ in range(30):
            step()
        torch.cuda.synchronize(); dt = (time.time() - t) / 30
        n = 130_000  # about train_audio crops + soundscape windows per epoch
        print(f"{name} batch {bs}: {dt * 1000:.0f} ms/step -> {n / bs * dt / 60:.0f} min per "
              f"epoch of {n} windows | peak mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
        del model, opt
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
"""


def model_dataset(exp: str) -> str:
    return f"birdclef-{exp}-model"


def _local_model_job(exp: str, name: str) -> dict[str, Job]:
    """Submission for a model trained locally and uploaded with `upload-model` (model.npz)."""
    return {
        f"submit-{exp}": Job(
            description=f"Submission notebook for {exp} (Perch v2 ONNX + uploaded model.npz)",
            datasets=[PERCH_ONNX_DATASET, WHEELS_DATASET, model_dataset(exp)],
            wheels=["onnxruntime"],
            submission=True,
            commands=[["SUBMIT", exp, name, "model.npz"]],
        )
    }


JOBS: dict[str, Job] = {
    **_exp_jobs("exp000", "exp000_melstats_logreg"),
    **_local_model_job("exp001", "exp001_perch_logreg"),
    **_local_model_job("exp002", "exp002_perch_logit_blend"),
    **_local_model_job("exp003", "exp003_postprocess"),
    **_local_model_job("exp004", "exp004_scape_weight"),
    **_local_model_job("exp006", "exp006_site_hour_priors"),
    "probe-onnx": Job(
        description="Time Perch v2 (ONNX Runtime) on real soundscapes on Kaggle's CPUs",
        datasets=[PERCH_ONNX_DATASET, WHEELS_DATASET],
        wheels=["onnxruntime"],
        commands=[["python", "-c", PROBE_ONNX]],
    ),
    "perch-targets": Job(
        description="Perch v2 (GPU) embeddings + target logits of all train_soundscapes",
        model_sources=[PERCH_V2_GPU],
        gpu=True,
        # Kaggle's maximum as the ceiling: a timeout throws away the run (more GPU to redo it).
        # The GPU time actually used is bounded by --hours below.
        timeout_sec=12 * 3600,
        commands=[
            # A quick end-to-end check first, so a bug fails in minutes, not hours.
            ["python", "-m", "birdclef.cnn.perch_targets", "--limit", "20", "--out", "/tmp/check"],
            # Soundscapes only (~128k windows, expected ~20-30 min); train_audio is trained on
            # its labels with random crops instead. Stops taking new files after 1 h and saves.
            [
                "python",
                "-m",
                "birdclef.cnn.perch_targets",
                "--sources",
                "soundscapes",
                "--hours",
                "1",
            ],
        ],
    ),
    "train-cnn": Job(
        description="Train the Perch-distilled CNN (EfficientNet-B0) and export it to ONNX",
        input_jobs=["perch-targets"],
        gpu=True,
        internet=True,  # pretrained ImageNet weights from timm, onnx from PyPI
        # Kaggle's maximum as the ceiling; the GPU time actually used is set by --hours below
        # (the learning-rate schedule runs on the clock and ends there, then the export).
        timeout_sec=12 * 3600,
        commands=[
            ["python", "-m", "pip", "install", "-q", "onnx"],
            ["python", "-m", "birdclef.cnn.train_cnn", "--hours", "3.5"],
        ],
    ),
    "screen-pseudo": Job(
        description="Screen pseudo-labeled soundscape rows for the Perch logreg (CPU only)",
        datasets=[CACHE_DATASET],
        # Kaggle's maximum as the ceiling; --hours bounds the run and saves partial results.
        timeout_sec=12 * 3600,
        commands=[
            [
                "python",
                "-m",
                "birdclef.pseudo",
                "--windows",
                "30000",
                "--weights",
                "1,3",
                "--jobs",
                "4",
                "--hours",
                "10",
            ]
        ],
    ),
    "probe-gpu": Job(
        description="Time Perch v2 on the GPU, audio decoding, and CNN training steps",
        model_sources=[PERCH_V2_GPU],
        gpu=True,
        internet=True,  # pretrained CNN weights from timm
        timeout_sec=3600,
        commands=[["python", "-c", PROBE_GPU_PERCH], ["python", "-c", PROBE_GPU_CNN]],
    ),
    "probe-perch": Job(
        description="Check that Perch v2 (CPU) loads on Kaggle and time it",
        model_sources=[PERCH_V2_CPU],
        commands=[["python", "-c", PROBE_PERCH]],
    ),
}


# --------------------------------------------------------------------------- run.py template

RUN_TEMPLATE = r'''"""birdclef-2026 job "{job}" (generated by scripts/kaggle_job.py; do not edit by hand).

{description}
"""
import base64, io, os, shutil, subprocess, sys, tarfile, time
from pathlib import Path

PAYLOAD = "{payload}"
COMMANDS = {commands}
WHEELS = {wheels}
WORK = Path("/tmp/birdclef")
LOG = Path("/kaggle/working/job.log")
SMOKE_FILES = 20


def log(msg):
    line = f"[{{time.strftime('%H:%M:%S')}}] {{msg}}"
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def run(cmd):
    log("$ " + " ".join(cmd))
    env = dict(os.environ, PYTHONPATH=str(WORK / "src"), PYTHONUNBUFFERED="1")
    # Stream the output line by line, so progress is visible while a long job runs and
    # is kept if the job is stopped (a timeout keeps the log but not buffered output).
    proc = subprocess.Popen(cmd, cwd="/kaggle/working", env=env, text=True, bufsize=1,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    with LOG.open("a") as f:
        for line in proc.stdout:
            print(line, end="", flush=True)
            if "cuda_timer.cc" not in line:  # thousands of harmless XLA autotune notes
                f.write(line)
                f.flush()
    proc.wait()
    if proc.returncode != 0:
        raise SystemExit(f"command failed ({{proc.returncode}}): {{cmd}}")


def find_all(match):
    # Walk /kaggle/input without the audio folders (walking those takes minutes).
    hits = []
    for d, dirs, files in os.walk("/kaggle/input", followlinks=True):
        dirs[:] = [x for x in dirs if x not in ("train_audio", "train_soundscapes", "test_soundscapes")]
        hits += [Path(d) / f for f in files if match(f)]
    return sorted(hits)


def find(name):
    hits = find_all(lambda f: f == name)
    if not hits:
        raise SystemExit(f"{{name}} not found under /kaggle/input")
    return hits[0]


def data_root():
    for cand in (Path("/kaggle/input/birdclef-2026"), Path("/kaggle/input/competitions/birdclef-2026")):
        if cand.exists():
            return cand
    raise SystemExit("competition data not mounted")


def submit(exp, name, model_file="model.joblib"):
    model = find(model_file)
    log(f"model: {{model}}")
    test_dir = data_root() / "test_soundscapes"
    n_test = len(list(test_dir.glob("*.ogg")))
    log(f"test soundscapes: {{n_test}}")
    if n_test == 0:
        # Not being scored: time a small run on train_soundscapes to estimate the scored run.
        smoke = Path("/tmp/smoke")
        smoke.mkdir(exist_ok=True)
        for p in sorted((data_root() / "train_soundscapes").glob("*.ogg"))[:SMOKE_FILES]:
            (smoke / p.name).symlink_to(p)
        t0 = time.time()
        run([*{cli}, "predict", "--paths", "kaggle", "--exp", exp, "--model", str(model),
             "--input", str(smoke), "--output", "/kaggle/working/smoke_submission.csv",
             "--n-jobs", "4"])
        sec = time.time() - t0
        log(f"smoke: {{SMOKE_FILES}} files in {{sec:.1f}}s -> ~{{sec / SMOKE_FILES * 600 / 60:.1f}} min for 600 files")
        import pandas as pd
        sm = pd.read_csv("/kaggle/working/smoke_submission.csv")
        log(f"smoke submission: {{sm.shape[0]}} rows x {{sm.shape[1]}} cols, "
            f"probabilities in [{{sm.iloc[:, 1:].values.min():.3f}}, {{sm.iloc[:, 1:].values.max():.3f}}]")
    run([*{cli}, "predict", "--paths", "kaggle", "--exp", exp, "--model", str(model),
         "--output", "/kaggle/working/submission.csv", "--n-jobs", "4"])


def main():
    t0 = time.time()
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD)), mode="r:gz") as tar:
        if hasattr(tarfile, "data_filter"):
            tar.extractall(WORK, filter="data")
        else:
            tar.extractall(WORK)
    v = subprocess.run([sys.executable, "-c",
        "import sys, numpy, pandas, sklearn, scipy, soundfile, joblib, yaml; "
        "print('python', sys.version.split()[0], '| numpy', numpy.__version__, '| pandas', pandas.__version__, "
        "'| sklearn', sklearn.__version__, '| scipy', scipy.__version__, '| soundfile', soundfile.__version__)"],
        capture_output=True, text=True)
    log((v.stdout or v.stderr).strip())
    if WHEELS:
        found = [str(p.parent) for p in find_all(lambda f: f.endswith(".whl"))]
        if not found:
            raise SystemExit("wheels dataset not mounted")
        run([sys.executable, "-m", "pip", "install", "--no-index", "--find-links", found[0], *WHEELS])
    for cmd in COMMANDS:
        if cmd[0] == "SUBMIT":
            submit(*cmd[1:])
        else:
            run(cmd)
    log(f"done in {{time.time() - t0:.0f}}s")


main()
'''


# --------------------------------------------------------------------------- local side


def kaggle(*args: str, check: bool = True) -> str:
    proc = subprocess.run([sys.executable, "-m", "kaggle", *args], capture_output=True, text=True)
    out = (proc.stdout + proc.stderr).strip()
    if check and proc.returncode != 0:
        # Kernel and dataset refs are "<account>/birdclef-...": keep the account out of logs.
        msg = re.sub(
            r"[\w.-]+/(birdclef-)", r"<user>/\1", f"kaggle {' '.join(args)} failed:\n{out}"
        )
        raise SystemExit(mask(msg))
    return out


def mask(text: str) -> str:
    """Hide the account name in Kaggle URLs before printing them."""
    return re.sub(r"kaggle\.com/(code|datasets)/[^/\s]+/", r"kaggle.com/\1/<user>/", text)


def username() -> str:
    m = re.search(r"username:\s*(\S+)", kaggle("config", "view"))
    if not m or m.group(1) == "None":
        raise SystemExit("No Kaggle user name found; set up ~/.kaggle/kaggle.json first")
    return m.group(1)


def slug(job: str) -> str:
    return f"birdclef-{job}"


def build_payload() -> str:
    def skip(info: tarfile.TarInfo):
        return None if "__pycache__" in info.name or info.name.endswith(".pyc") else info

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for rel in PAYLOAD_PATHS:
            tar.add(REPO_ROOT / rel, arcname=rel, filter=skip)
    return base64.b64encode(buf.getvalue()).decode()


def build(job_name: str) -> Path:
    job = JOBS[job_name]
    user = username()
    job_dir = JOBS_ROOT / job_name
    job_dir.mkdir(parents=True, exist_ok=True)
    run_py = RUN_TEMPLATE.format(
        job=job_name,
        description=job.description,
        payload=build_payload(),
        commands=json.dumps(job.commands),
        wheels=json.dumps(job.wheels),
        cli=json.dumps(CLI),
    )
    (job_dir / "run.py").write_text(run_py, encoding="utf-8")
    meta = {
        "id": f"{user}/{slug(job_name)}",
        "title": slug(job_name),
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": job.gpu,
        "enable_tpu": False,
        "enable_internet": job.internet and not job.submission,
        "dataset_sources": [f"{user}/{d}" for d in job.datasets],
        "kernel_sources": [f"{user}/{slug(j)}" for j in job.input_jobs],
        "competition_sources": [COMPETITION],
        "model_sources": job.model_sources,
    }
    (job_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"built {job_dir}")
    return job_dir


def git_info() -> dict:
    def git(*a: str) -> str:
        return subprocess.run(["git", *a], capture_output=True, text=True, cwd=REPO_ROOT).stdout

    return {
        "git_commit": git("rev-parse", "--short", "HEAD").strip(),
        "git_dirty": bool(git("status", "--porcelain").strip()),
    }


def push(job_name: str) -> None:
    job_dir = build(job_name)
    out = kaggle("kernels", "push", "-p", str(job_dir), "-t", str(JOBS[job_name].timeout_sec))
    print(mask(out))
    m = re.search(r"version\s+(\d+)", out, re.IGNORECASE)
    info = {**git_info(), "version": int(m.group(1)) if m else None}
    (job_dir / "push_info.json").write_text(json.dumps(info), encoding="utf-8")


def status(job_name: str) -> str:
    out = kaggle("kernels", "status", f"{username()}/{slug(job_name)}")
    m = re.search(r'status "?(?:KernelWorkerStatus\.)?(\w+)', out)
    return (m.group(1) if m else out).upper()


def output(job_name: str, *, models: bool = False) -> Path:
    out_dir = JOBS_ROOT / job_name / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    kaggle(
        "kernels",
        "output",
        f"{username()}/{slug(job_name)}",
        "-p",
        str(out_dir),
        "-o",
        "-q",
        "--file-pattern",
        MODEL_FILES if models else SMALL_FILES,
        "--page-size",
        "200",
    )
    files = sorted(str(p.relative_to(out_dir)) for p in out_dir.rglob("*") if p.is_file())
    print(f"downloaded to {out_dir}: {files}")
    return out_dir


def submit(job_name: str, *, yes: bool, message: str) -> None:
    if not JOBS[job_name].submission:
        raise SystemExit(f"{job_name} is not a submission job")
    if not yes:
        raise SystemExit("Submitting needs a human decision: add --yes once it is approved")
    info = json.loads((JOBS_ROOT / job_name / "push_info.json").read_text(encoding="utf-8"))
    if not info.get("version"):
        raise SystemExit("Unknown notebook version; check push_info.json")
    print(
        kaggle(
            "competitions",
            "submit",
            COMPETITION,
            "-k",
            f"{username()}/{slug(job_name)}",
            "-v",
            str(info["version"]),
            "-f",
            "submission.csv",
            "-m",
            message,
        )
    )


def upload_model(exp: str, name: str) -> None:
    """Create or update the private dataset holding outputs/<name>/model.npz.

    model.npz holds only model weights and metadata (numbers, species codes, settings),
    no competition audio or tables.
    """
    model = REPO_ROOT / "outputs" / name / "model.npz"
    if not model.exists():
        raise SystemExit(f"{model} not found; run `birdclef train --exp {exp}` first")
    ds = model_dataset(exp)
    ds_dir = JOBS_ROOT / "datasets" / ds
    ds_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(model, ds_dir / "model.npz")
    meta = {
        "title": ds,
        "id": f"{username()}/{ds}",
        "licenses": [{"name": "other"}],
        "description": f"{exp} model weights (numpy, portable) for the private submission notebook.",
    }
    (ds_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    exists = "ready" in kaggle("datasets", "status", meta["id"], check=False)
    if exists:
        out = kaggle("datasets", "version", "-p", str(ds_dir), "-m", git_info()["git_commit"], "-q")
    else:
        out = kaggle("datasets", "create", "-p", str(ds_dir), "-q")
    print(mask(out))


def upload_cache(paths: list[Path]) -> None:
    """Create or update the private dataset CACHE_DATASET with the given local files.

    Derived competition data (feature caches, fold files, predictions): it goes only to your
    own private Kaggle dataset (allowed by CLAUDE.md rule 3), never to git or the web.
    """
    ds_dir = JOBS_ROOT / "datasets" / CACHE_DATASET
    if ds_dir.exists():
        shutil.rmtree(ds_dir)
    ds_dir.mkdir(parents=True)
    for p in paths:
        if not p.is_file():
            raise SystemExit(f"{p} not found")
        try:  # a hard link: no copy of large files, and the CLI sees a plain file
            os.link(p, ds_dir / p.name)
        except OSError:
            shutil.copy2(p, ds_dir / p.name)
    meta = {
        "title": CACHE_DATASET,
        "id": f"{username()}/{CACHE_DATASET}",
        "licenses": [{"name": "other"}],
        "description": "Private derived data for this repository's Kaggle CPU jobs.",
    }
    (ds_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    exists = "ready" in kaggle("datasets", "status", meta["id"], check=False)
    if exists:
        out = kaggle("datasets", "version", "-p", str(ds_dir), "-m", git_info()["git_commit"], "-q")
    else:
        out = kaggle("datasets", "create", "-p", str(ds_dir), "-q")
    print(mask(out))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "action",
        choices=[
            "build",
            "push",
            "status",
            "output",
            "submit",
            "list",
            "upload-model",
            "upload-cache",
        ],
    )
    p.add_argument("job", nargs="?")
    p.add_argument("files", nargs="*", help="upload-cache: local files to upload")
    p.add_argument("--yes", action="store_true", help="confirm a submission (human decision)")
    p.add_argument("-m", "--message", default="", help="submission message")
    p.add_argument("--models", action="store_true", help="output: also download .onnx models")
    a = p.parse_args(argv)
    if a.action == "list":
        for name, job in JOBS.items():
            print(f"{name:<20} {job.description}")
        return 0
    if a.action == "upload-model":
        exp = (a.job or "").removeprefix("submit-")
        cmds = JOBS.get(f"submit-{exp}")
        if not cmds or cmds.commands[0][-1] != "model.npz":
            raise SystemExit("usage: upload-model <exp>  (an exp with a local-model submit job)")
        upload_model(exp, cmds.commands[0][2])
        return 0
    if a.action == "upload-cache":
        upload_cache([Path(x) for x in [a.job, *a.files] if x])
        return 0
    if a.job not in JOBS:
        raise SystemExit(f"unknown job {a.job!r}; see `list`")
    if a.action == "build":
        build(a.job)
    elif a.action == "push":
        push(a.job)
    elif a.action == "status":
        print(status(a.job))
    elif a.action == "output":
        output(a.job, models=a.models)
    elif a.action == "submit":
        submit(a.job, yes=a.yes, message=a.message or f"{a.job} (late submission)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
