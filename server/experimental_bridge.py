"""Run an upstream model in its own environment. No remote audio upload."""
import argparse
import os
import shutil
import sys
from pathlib import Path

def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument("engine", choices=["vevo2","soulx"])
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--original-text", type=Path)
    p.add_argument("--target-text", type=Path)
    p.add_argument("--guide", type=Path)
    p.add_argument("--seed", type=int, default=42)
    args=p.parse_args(argv)
    repo=args.repo.resolve()
    os.chdir(repo)
    sys.path.insert(0,str(repo))
    import numpy as np
    import torch
    import random
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.engine=="vevo2":
        from models.svc.vevo2 import infer_vevo2_ar as vevo
        if args.original_text is None or args.target_text is None:
            p.error("Vevo2 requires both lyric text files")
        if getattr(vevo, 'inference_pipeline', None) is None:
            vevo.inference_pipeline=vevo.load_inference_pipeline()
        target=args.target_text.read_text(encoding="utf-8")
        source=args.original_text.read_text(encoding="utf-8")
        if args.seed in (42, 73):
            vevo.vevo2_editing(tgt_text=target, raw_wav_path=str(args.reference),
                               raw_text=source, output_path=str(args.output))
        else:
            # Additional, conservative AR sampling candidates; identical
            # reference conditioning, acoustic model and diffusion step count.
            ref=str(args.reference)
            audio=vevo.inference_pipeline.inference_ar_and_fm(
                target_text=target, prosody_wav_path=ref,
                style_ref_wav_path=ref, style_ref_wav_text=source,
                timbre_ref_wav_path=ref, use_prosody_code=True,
                top_k=15 if args.seed==109 else 8,
                top_p=.8 if args.seed==109 else .7,
                temperature=.8 if args.seed==109 else .65,
                flow_matching_steps=32)
            vevo.save_audio(audio, output_path=str(args.output))
    else:
        if args.guide is None:
            p.error("SoulX requires sung guide audio")
        # Use the official SVC preprocessing and inference paths. Neither track
        # requires vocal separation; both are already isolated vocals.
        from webui_svc import APP_STATE, _trim_and_save_audio
        session=args.output.parent/"soulx-session"
        session.mkdir(parents=True,exist_ok=True)
        prompt=session/"prompt.wav"
        target=session/"target.wav"
        _trim_and_save_audio(str(args.reference),prompt,30)
        _trim_and_save_audio(str(args.guide),target,600)
        ok,msg,pw,pf=APP_STATE.run_preprocess(prompt,session/"prompt-meta",False)
        if not ok:
            raise RuntimeError(msg)
        ok,msg,tw,tf=APP_STATE.run_preprocess(target,session/"target-meta",False)
        if not ok:
            raise RuntimeError(msg)
        ok,msg,generated=APP_STATE.run_svc(pw,tw,pf,tf,session,False,False,0,32,1.0,args.seed)
        if not ok or generated is None:
            raise RuntimeError(msg)
        shutil.copyfile(generated,args.output)
    if not args.output.is_file() or args.output.stat().st_size<44:
        raise RuntimeError("No audio generated")

if __name__=="__main__":
    main()
