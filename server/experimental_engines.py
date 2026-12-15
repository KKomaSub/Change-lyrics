"""Opt-in model adapters. Candidate validation remains in main.py."""
import os
import subprocess
from pathlib import Path
import numpy as np
import soundfile as sf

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
    with log.open("w",encoding="utf-8") as out:
        subprocess.run(command,stdout=out,stderr=subprocess.STDOUT,
                       stdin=subprocess.DEVNULL,timeout=int(os.getenv("LYRIC_ENGINE_TIMEOUT","7200")),check=True)
    if not output.is_file():
        raise RuntimeError("Engine did not generate audio")
    return output

def pitch_quality(candidate, reference, rate):
    """Compare voiced F0 in the same time positions; penalize missing voicing."""
    import pyworld
    def f0(x):
        mono=np.ascontiguousarray(np.mean(x,axis=1),dtype=np.float64)
        y,t=pyworld.harvest(mono,rate,f0_floor=65,f0_ceil=1100,frame_period=10)
        return pyworld.stonemask(mono,y,t,rate)
    a,b=f0(candidate),f0(reference)
    size=min(len(a),len(b))
    a,b=a[:size],b[:size]
    voiced=b>0
    both=voiced & (a>0)
    if voiced.sum()<5 or both.sum()<5:
        return 0.0,float("inf")
    coverage=float(both.sum()/voiced.sum())
    cents=float(np.median(np.abs(1200*np.log2(a[both]/b[both]))))
    return coverage,cents
