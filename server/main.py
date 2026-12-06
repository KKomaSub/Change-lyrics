"""Single-user audio processing server. Run one uvicorn worker only."""
import os, sys, json, uuid, hmac, threading, subprocess, tempfile, shutil, re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI, Request, HTTPException, Depends
from fastapi.responses import FileResponse
import numpy as np
import soundfile as sf

from synthesis import HANGUL, edit_vocals, find_editor

ROOT=Path(os.environ.get('LYRIC_DATA','jobs')).resolve(); ROOT.mkdir(parents=True,exist_ok=True)
KEY=os.environ.get('LYRIC_KEY',''); MODEL=Path(os.environ.get('YING_DIR','YingMusic-Singer-Plus')).resolve()
PY=os.environ.get('YING_PYTHON',sys.executable); DEVICE=os.environ.get('LYRIC_DEVICE','cpu')
MAX_BYTES=100_000_000; SR=44100
app=FastAPI(title='Lyric Edit'); pool=ThreadPoolExecutor(max_workers=1); lock=threading.RLock()

def auth(request:Request):
    if not KEY or not hmac.compare_digest(request.headers.get('authorization',''), 'Bearer '+KEY): raise HTTPException(401,'Invalid access key')

def folder(id):
    if not re.fullmatch(r'[a-f0-9]{32}',id) or not (ROOT/id/'state.json').exists(): raise HTTPException(404,'Unknown job')
    return ROOT/id

def state(d):
    with lock: return json.loads((d/'state.json').read_text(encoding='utf-8'))

def update(d,**kw):
    with lock:
        s=state(d) if (d/'state.json').exists() else {}; s.update(kw)
        p=d/'state.tmp'; p.write_text(json.dumps(s,ensure_ascii=False),encoding='utf-8'); p.replace(d/'state.json')
    return s

def run(*args,cwd=None):
    subprocess.run([str(x) for x in args],cwd=cwd,check=True,stdin=subprocess.DEVNULL,timeout=3600)

def decode(src,dst):
    run('ffmpeg','-nostdin','-v','error','-y','-i',src,'-t','601','-vn','-ac','2','-ar',SR,'-c:a','pcm_f32le',dst)
    if not 0 < sf.info(dst).duration <= 600: raise ValueError('음원 길이는 최대 10분입니다.')

def guarded(d,fn,*args):
    try: fn(d,*args)
    except Exception as exc:
        print(repr(exc),file=sys.stderr,flush=True); update(d,state='error',message='처리 실패: '+str(exc)[:300])

@app.post('/jobs',dependencies=[Depends(auth)])
async def create(request:Request):
    data=await request.json(); mode=data.get('mode')
    if mode not in ('mix','split') or data.get('authorized') is not True: raise HTTPException(400,'Permission and mode required')
    id=uuid.uuid4().hex; d=ROOT/id; d.mkdir(); return update(d,id=id,mode=mode,state='upload',progress=0,message='파일 대기',segments=[])

@app.put('/jobs/{id}/{kind}',dependencies=[Depends(auth)])
async def upload(id:str,kind:str,request:Request):
    d=folder(id)
    if kind not in ('audio','instrumental') or state(d)['state']!='upload': raise HTTPException(409,'Upload not allowed')
    tmp=d/(kind+'.'+uuid.uuid4().hex+'.part'); size=0
    try:
        with tmp.open('wb') as out:
            async for chunk in request.stream():
                size+=len(chunk)
                if size>MAX_BYTES: raise HTTPException(413,'File too large')
                out.write(chunk)
        if not size: raise HTTPException(400,'Empty audio')
        with lock:
            if state(d)['state']!='upload': raise HTTPException(409,'Job started')
            tmp.replace(d/(kind+'.input'))
    finally: tmp.unlink(missing_ok=True)
    return {'bytes':size}

@app.post('/jobs/{id}/analyze',dependencies=[Depends(auth)])
def analyze(id:str):
    d=folder(id)
    with lock:
        s=state(d)
        if s['state']!='upload' or not (d/'audio.input').exists() or (s['mode']=='split' and not (d/'instrumental.input').exists()): raise HTTPException(409,'Missing audio or already started')
        update(d,state='queued',progress=0,message='분석 대기'); pool.submit(guarded,d,analyze_worker)
    return {'ok':True}

def analyze_worker(d):
    update(d,state='analyzing',progress=5,message='음원 디코딩')
    if state(d)['mode']=='mix':
        decode(d/'audio.input',d/'original.wav'); update(d,progress=15,message='보컬과 반주 분리 중')
        run(sys.executable,'-m','demucs','--two-stems=vocals','-n','htdemucs','-d',DEVICE,'-o',d/'separated',d/'original.wav')
        p=d/'separated'/'htdemucs'/'original'; decode(p/'vocals.wav',d/'vocals.wav'); decode(p/'no_vocals.wav',d/'instrumental.wav')
    else:
        decode(d/'audio.input',d/'vocals.wav'); decode(d/'instrumental.input',d/'instrumental.wav')
    update(d,progress=45,message='가사 인식 모델 로드')
    from faster_whisper import WhisperModel
    model=WhisperModel(os.getenv('WHISPER_MODEL','small' if DEVICE=='cpu' else 'large-v3'),device=DEVICE,compute_type='float16' if DEVICE=='cuda' else 'int8')
    gen,info=model.transcribe(str(d/'vocals.wav'),beam_size=5,vad_filter=False,condition_on_previous_text=False)
    duration=sf.info(d/'vocals.wav').duration; segments=[]; last=0
    for seg in gen:
        a=max(last,float(seg.start)); b=min(duration,float(seg.end)); text=seg.text.strip()
        if text and b-a>=0.2: segments.append({'start':a,'end':b,'text':text}); last=b
        update(d,progress=min(95,50+int(45*b/max(duration,1))),message='전체 가사 인식 중')
    del model
    if not segments: raise ValueError('가사를 인식하지 못했습니다.')
    update(d,state='ready',progress=100,message='가사를 확인하고 수정하세요',segments=segments,language=info.language)

@app.get('/healthz')
def health():
    return {'service': 'lyric-edit-origin', 'singing_editor_installed': find_editor() is not None}

@app.get('/jobs/{id}',dependencies=[Depends(auth)])
def get(id:str): return state(folder(id))

@app.post('/jobs/{id}/render',dependencies=[Depends(auth)])
async def render(id:str,request:Request):
    d=folder(id); data=await request.json(); lyrics=data.get('lyrics')
    with lock:
        s=state(d)
        if s['state'] not in ('ready','done'): raise HTTPException(409,'Not ready')
        if not isinstance(lyrics,list) or len(lyrics)!=len(s['segments']) or any(not isinstance(x,str) or len(x)>1000 or '|' in x for x in lyrics): raise HTTPException(400,'Keep segment count and omit pipe characters')
        changes=[(x,y) for x,y in zip(s['segments'],lyrics) if x['text'].strip()!=y.strip()]
        new_lines = [new for _, new in changes if new]
        editor = find_editor()
        if new_lines and editor is None:
            if s.get('language') == 'ko' or any(HANGUL.search(line) for line in new_lines):
                raise HTTPException(503, '한국어 합성 모델이 서버에 설치되어 있지 않습니다.')
            if s.get('language') not in ('en', 'zh'):
                raise HTTPException(503, '이 언어를 처리할 합성 모델이 서버에 설치되어 있지 않습니다.')
            if not (MODEL / 'infer_api.py').is_file():
                raise HTTPException(503, '보컬 합성 모델이 서버에 설치되어 있지 않습니다.')
        update(d,state='queued',progress=0,message='음악 생성 대기');pool.submit(guarded,d,render_worker,lyrics)
    return {'ok':True}

def fit(x,n):
    if len(x)>=n: return x[:n].copy()
    return np.pad(x,((0,n-len(x)),(0,0)))

def render_worker(d,lyrics):
    s=state(d); update(d,state='rendering',progress=5,message='변경된 가사 비교')
    vocal,_=sf.read(d/'vocals.wav',dtype='float32',always_2d=True); inst,_=sf.read(d/'instrumental.wav',dtype='float32',always_2d=True)
    changes=[(seg,new.strip()) for seg,new in zip(s['segments'],lyrics) if seg['text'].strip()!=new.strip()]
    if s['mode']=='mix': base,_=sf.read(d/'original.wav',dtype='float32',always_2d=True)
    else:
        n=max(len(vocal),len(inst));base=fit(inst,n)+fit(vocal,n)
    edited=base.copy()
    editor = find_editor() if changes else None
    for i,(seg,new) in enumerate(changes):
        a=max(0,round(seg['start']*SR));b=min(len(vocal),len(base),round(seg['end']*SR));n=b-a
        if n<=0: continue
        old=vocal[a:b]; update(d,progress=10+int(80*i/max(1,len(changes))),message=f'변경 구간 {i+1}/{len(changes)} 합성 중')
        if new:
            with tempfile.TemporaryDirectory(dir=d) as td:
                td=Path(td); ref=td/'ref.wav'; out=td/'out.wav'; decoded=td/'decoded.wav';sf.write(ref,old,SR,subtype='FLOAT')
                if editor is not None:
                    out = edit_vocals(editor, ref, td, new, s.get('language'))
                else:
                    run(PY,MODEL/'infer_api.py','--ref_audio',ref,'--melody_audio',ref,'--ref_text',seg['text'].replace('|',' '),'--target_text',new,'--output',out,cwd=MODEL)
                decode(out,decoded); replacement,_=sf.read(decoded,dtype='float32',always_2d=True)
                # Match segment duration with a pitch-preserving tempo adjustment.
                ratio=len(replacement)/n
                if not .5<=ratio<=2: raise ValueError('합성 구간 길이 차이가 너무 큽니다. 가사를 짧게 조정하세요.')
                if abs(ratio-1)>.015:
                    adjusted=td/'fit.wav';run('ffmpeg','-nostdin','-v','error','-y','-i',decoded,'-af',f'atempo={ratio:.8f}','-c:a','pcm_f32le',adjusted); replacement,_=sf.read(adjusted,dtype='float32',always_2d=True)
                replacement=fit(replacement,n)
        else: replacement=np.zeros_like(old)
        fade=min(round(.035*SR),n//2); weight=np.ones((n,1),dtype=np.float32)
        if fade: weight[:fade,0]=np.linspace(0,1,fade);weight[-fade:,0]=np.linspace(1,0,fade)
        edited[a:b]+=(replacement-old)*weight
    update(d,progress=95,message='원곡 반주와 합성 및 WAV 저장')
    clipping=bool(np.max(np.abs(edited))>1); temp=d/'result.tmp.wav';sf.write(temp,np.clip(edited,-1,1),SR,subtype='PCM_16');temp.replace(d/'result.wav')
    update(d,state='done',progress=100,message='생성 완료'+(' (일부 피크 클리핑 가능)' if clipping else ''),edited_lyrics=lyrics)

@app.get('/jobs/{id}/result',dependencies=[Depends(auth)])
def result(id:str):
    d=folder(id)
    if state(d)['state']!='done' or not (d/'result.wav').exists(): raise HTTPException(409,'Not ready')
    return FileResponse(d/'result.wav',media_type='audio/wav',filename='LyricEdit.wav')

@app.on_event('startup')
def recover():
    for d in ROOT.iterdir():
        if (d/'state.json').exists() and state(d).get('state') in ('queued','analyzing','rendering'):
            update(d,state='error',message='서버가 재시작되어 작업이 중단되었습니다. 다시 분석하세요.')
