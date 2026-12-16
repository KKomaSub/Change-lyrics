"""Opt-in model adapters. Candidate validation remains in main.py."""
import os
import atexit
import json
import queue
import threading
import time
import subprocess
from pathlib import Path
import numpy as np
import soundfile as sf

_worker = None

def memory_available():
    """Best-effort WSL/Linux host and cgroup available bytes; None if unknown."""
    limits = []
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                limits.append(int(line.split()[1]) * 1024)
                break
    except (OSError, ValueError):
        pass
    try:
        cap = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        if cap != "max":
            limits.append(max(0, int(cap) - int(Path("/sys/fs/cgroup/memory.current").read_text())))
    except (OSError, ValueError):
        pass
    return min(limits) if limits else None

def memory_low(mib=1536):
    value = memory_available()
    return value is not None and value < mib * 1024 * 1024

def reuse_enabled():
    return os.getenv("LYRIC_REUSE_MODELS", "1") != "0"

class Worker:
    def __init__(self, python, engine, job_root):
        self.engine = engine
        self.python = python
        self.root = job_root
        self.log = job_root / f"worker-{engine}.log"
        self.responses = queue.Queue()
        self.calls = 0
        with self.log.open("ab") as out:
            self.process = subprocess.Popen(
                [python, "-u", str(Path(__file__).with_name("experimental_worker.py").resolve())],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=out,
                text=True, encoding="utf-8", bufsize=1, start_new_session=True)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        try:
            for line in self.process.stdout:
                self.responses.put(line)
        finally:
            self.responses.put(None)

    def close(self):
        p = self.process
        if p.poll() is None:
            try:
                p.stdin.close()
                p.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired):
                p.kill()
                p.wait()
        for stream in (p.stdin, p.stdout):
            if stream and not stream.closed:
                stream.close()

    def run(self, argv, log, timeout):
        self.calls += 1
        with log.open("w", encoding="utf-8") as out:
            out.write(f"Persistent worker request {self.calls}; log: {self.log}\n")
            out.flush()
            self.process.stdin.write(json.dumps({"argv": argv}, ensure_ascii=True) + "\n")
            self.process.stdin.flush()
            try:
                response = self.responses.get(timeout=timeout)
            except queue.Empty:
                raise TimeoutError(f"Inference timed out after {timeout}s; see {self.log}")
            if response is None:
                raise RuntimeError(f"Inference worker exited: {self.process.poll()}; see {self.log}")
            result = json.loads(response)
            out.write(json.dumps(result, ensure_ascii=False, indent=2))
            if not result.get("ok"):
                raise RuntimeError(result.get("error", "Inference failed"))
            return result

def close_workers():
    global _worker
    worker, _worker = _worker, None
    if worker is not None:
        worker.close()

atexit.register(close_workers)

def _run_engine(command, engine, work, log):
    global _worker
    timeout = int(os.getenv("LYRIC_ENGINE_TIMEOUT", "7200"))
    if not reuse_enabled():
        with log.open("w", encoding="utf-8") as out:
            subprocess.run(command, stdout=out, stderr=subprocess.STDOUT,
                           stdin=subprocess.DEVNULL, timeout=timeout, check=True)
        return
    # Retain just one heavy model, never both in memory on CPU.
    job_root = work.parent.parent
    if (_worker is not None and
            (_worker.engine != engine or _worker.python != command[0] or
             _worker.root != job_root or _worker.process.poll() is not None)):
        close_workers()
    try:
        if _worker is None:
            _worker = Worker(command[0], engine, job_root)
        _worker.run(command[2:], log, timeout)
    except Exception:
        close_workers()
        raise

def mode():
    value=os.getenv("LYRIC_EXPERIMENTAL_ENGINE","").lower()
    if value not in ("","vevo2","soulx","auto"):
        raise ValueError("Unknown LYRIC_EXPERIMENTAL_ENGINE")
    return value

def configured(engine):
    key=engine.upper()
    repo=os.getenv("LYRIC_"+key+"_DIR","")
    python=os.getenv("LYRIC_"+key+"_PYTHON","")
    return bool(repo and python and Path(repo).is_dir() and Path(python).is_file())

def candidates():
    selected=mode()
    return [e for e in ("vevo2","soulx") if selected in (e,"auto") and configured(e)]

def guide_path(index):
    root=os.getenv("LYRIC_DIFFSINGER_GUIDES")
    if root:
        path=Path(root)/f"{index:04d}.wav"
        if path.is_file():
            return path.resolve()
    return None

def generate(engine, original, rate, source_text, target_text, work, guide=None, seed=42):
    work=Path(work).resolve()
    work.mkdir(parents=True,exist_ok=True)
    ref=work/"reference.wav"
    source=work/"source.txt"
    target=work/"target.txt"
    output=work/"generated.wav"
    output.unlink(missing_ok=True)
    sf.write(ref, original, rate, subtype="PCM_16")
    source.write_text(source_text,encoding="utf-8")
    target.write_text(target_text,encoding="utf-8")
    key=engine.upper()
    command=[os.environ["LYRIC_"+key+"_PYTHON"],
        str(Path(__file__).with_name("experimental_bridge.py").resolve()),engine,
        "--repo",os.environ["LYRIC_"+key+"_DIR"],"--reference",str(ref),
        "--original-text",str(source),"--target-text",str(target),
        "--output",str(output),"--seed",str(seed)]
    if engine=="soulx":
        if guide is None:
            raise ValueError("SoulX requires a guide")
        if isinstance(guide,(str,Path)):
            path=Path(guide).resolve()
        else:
            path=work/"guide.wav"
            sf.write(path,guide,rate,subtype="PCM_16")
        command.extend(["--guide",str(path)])
    log=work/"engine.log"
    _run_engine(command, engine, work, log)
    if not output.is_file():
        raise RuntimeError("Engine did not generate audio")
    return output

def pitch_curve(x, rate):
    import pyworld
    mono=np.ascontiguousarray(np.mean(x,axis=1),dtype=np.float64)
    y,t=pyworld.harvest(mono,rate,f0_floor=65,f0_ceil=1100,frame_period=10)
    return pyworld.stonemask(mono,y,t,rate)

def pitch_quality(candidate, reference, rate, *, reference_curve=None):
    """Compare voiced F0 in the same time positions; penalize missing voicing."""
    a = pitch_curve(candidate, rate)
    b = pitch_curve(reference, rate) if reference_curve is None else reference_curve
    size=min(len(a),len(b))
    a,b=a[:size],b[:size]
    voiced=b>0
    both=voiced & (a>0)
    if voiced.sum()<5 or both.sum()<5:
        return 0.0,float("inf")
    coverage=float(both.sum()/voiced.sum())
    cents=float(np.median(np.abs(1200*np.log2(a[both]/b[both]))))
    return coverage,cents


def align_small_offset(candidate, reference, rate, reference_curve):
    """Conservative whole-phrase shift: no pitch change or interior resampling.

    Only propose a shift when the original F0/voicing agreement improves
    and essentially no signal energy is removed at the boundary.
    """
    a = pitch_curve(candidate, rate)
    b = reference_curve
    size = min(len(a), len(b))
    a, b = a[:size], b[:size]
    if size < 20 or np.count_nonzero(b) < 10:
        return None, 0
    def quality(curve):
        v = b > 0
        both = v & (curve > 0)
        if both.sum() < 5:
            return float("inf"), 0.
        coverage = both.sum() / v.sum()
        extra = np.count_nonzero((~v) & (curve > 0)) / max(1, v.sum())
        cents = np.median(np.abs(1200*np.log2(curve[both]/b[both])))
        return float(cents + 200*(1-coverage) + 100*extra), float(coverage)
    base, base_cov = quality(a)
    best = (base, 0)
    energy = float(np.sum(candidate.astype(np.float64)**2))
    if energy <= 1e-10:
        return None, 0
    for shift in range(-12, 13):
        if not shift:
            continue
        samples = round(shift * rate / 100)
        if abs(samples) >= len(candidate):
            continue
        removed = candidate[-samples:] if samples > 0 else candidate[: -samples]
        if float(np.sum(removed.astype(np.float64)**2)) > .005 * energy:
            continue
        curve = np.zeros_like(a)
        if shift > 0:
            curve[shift:] = a[:-shift]
        else:
            curve[:shift] = a[-shift:]
        cost, cov = quality(curve)
        if cov >= base_cov - .01 and cost + 8 < base and cost < best[0]:
            best = (cost, shift)
    if not best[1]:
        return None, 0
    samples = round(best[1] * rate / 100)
    result = np.zeros_like(candidate)
    if samples > 0:
        result[samples:] = candidate[:-samples]
    else:
        result[:samples] = candidate[-samples:]
    # Smooth only the new seam, not the vocal body.
    fade = min(round(.004 * rate), len(candidate)-abs(samples))
    if fade > 0:
        if samples > 0:
            result[samples:samples+fade] *= np.linspace(0, 1, fade)[:, None]
        else:
            stop = len(candidate)+samples
            result[stop-fade:stop] *= np.linspace(1, 0, fade)[:, None]
    return result, best[1]*10
