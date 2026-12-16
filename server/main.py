"""Single-user audio processing server. Run one uvicorn worker only."""
import os, sys, json, uuid, hmac, threading, subprocess, tempfile, shutil, re, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI, Request, HTTPException, Depends
from fastapi.responses import FileResponse
import numpy as np
import soundfile as sf

import experimental_engines as experimental

from synthesis import (
    HANGUL, SynthesisFailure, active_level, comparable_lyrics, edit_match_score,
    edit_vocals, find_editor, load_transcriber, lyric_language, recognize_candidate, sung_transcript,
)

ROOT=Path(os.environ.get('LYRIC_DATA','jobs')).resolve(); ROOT.mkdir(parents=True,exist_ok=True)
KEY=os.environ.get('LYRIC_KEY',''); MODEL=Path(os.environ.get('YING_DIR','YingMusic-Singer-Plus')).resolve()
PY=os.environ.get('YING_PYTHON',sys.executable); DEVICE=os.environ.get('LYRIC_DEVICE','cpu')
GUIDE_MODELS = os.getenv('LYRIC_GUIDE_MODEL_DIR')
SINGER_MODELS = os.getenv('LYRIC_SINGER_MODEL_DIR')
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
    finally:
        if fn is render_worker:
            experimental.close_workers()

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
    model=load_transcriber(DEVICE)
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
    return {'service': 'lyric-edit-origin', 'singing_editor_installed': find_editor() is not None,
            'singer_conversion_enabled': bool(SINGER_MODELS),
            'experimental_engine': experimental.mode(),
            'experimental_configured_engines': experimental.candidates()}

@app.get('/jobs/{id}',dependencies=[Depends(auth)])
def get(id:str): return state(folder(id))

def edit_languages(original, wanted, song_language):
    source = 'ko' if HANGUL.search(original) else song_language
    return source, lyric_language(wanted, source)


def has_pronunciation_guide(source, target):
    return bool(GUIDE_MODELS and (target == 'ko' or (target == 'en' and source == 'ko')))


@app.post('/jobs/{id}/render',dependencies=[Depends(auth)])
async def render(id:str,request:Request):
    d=folder(id); data=await request.json(); lyrics=data.get('lyrics')
    with lock:
        s=state(d)
        if s['state'] not in ('ready','done'): raise HTTPException(409,'Not ready')
        if not isinstance(lyrics,list) or len(lyrics)!=len(s['segments']) or any(not isinstance(x,str) or len(x)>1000 or '|' in x for x in lyrics): raise HTTPException(400,'Keep segment count and omit pipe characters')
        changes=[(x,y) for x,y in zip(s['segments'],lyrics) if x['text'].strip()!=y.strip()]
        new_lines = [edit_languages(seg['text'], new, s.get('language')) for seg, new in changes if new.strip()]
        editor = find_editor()
        if new_lines and experimental.mode() and not experimental.candidates():
            raise HTTPException(503, '선택한 실험 엔진의 로컬 환경을 먼저 설치하세요.')
        if new_lines and editor is None and not experimental.mode():
            unsupported = [(source, target) for source, target in new_lines
                           if not has_pronunciation_guide(source, target)]
            if any(target == 'ko' for _, target in unsupported):
                raise HTTPException(503, '한국어 합성 모델이 서버에 설치되어 있지 않습니다.')
            if any(target not in ('en', 'zh') for _, target in unsupported):
                raise HTTPException(503, '이 언어를 처리할 합성 모델이 서버에 설치되어 있지 않습니다.')
            if unsupported and not (MODEL / 'infer_api.py').is_file():
                raise HTTPException(503, '보컬 합성 모델이 서버에 설치되어 있지 않습니다.')
        update(d,state='queued',progress=0,message='음악 생성 대기');pool.submit(guarded,d,render_worker,lyrics)
    return {'ok':True}

def fit(x,n):
    if len(x)>=n: return x[:n].copy()
    return np.pad(x,((0,n-len(x)),(0,0)))

def restore_stem_levels(original, vocals, backing):
    """Undo independent gain normalization when the stems match the mix."""
    length = min(len(original), len(vocals), len(backing))
    if length < SR // 4:
        return vocals, backing
    step = max(1, length // 120_000)
    source = original[:length:step].ravel().astype('float64')
    stems = np.column_stack((vocals[:length:step].ravel(), backing[:length:step].ravel()))
    factors, _, rank, _ = np.linalg.lstsq(stems.astype('float64'), source, rcond=None)
    if rank != 2 or np.any((factors < .98) | (factors > 3)):
        return vocals, backing
    residual = np.linalg.norm(source - stems @ factors)
    before = np.linalg.norm(source - stems.sum(axis=1))
    if residual > min(.45 * before, .035 * np.linalg.norm(source)) or before <= 1e-5:
        return vocals, backing
    return vocals * np.float32(factors[0]), backing * np.float32(factors[1])


def mix_edited_segment(original, vocal, backing):
    length = len(original)
    fade = min(round(.035 * SR), length // 2)
    weight = np.ones((length, 1), dtype=np.float32)
    if fade:
        weight[:fade, 0] = np.linspace(0, 1, fade)
        weight[-fade:, 0] = np.linspace(1, 0, fade)
    return original + (backing + vocal - original) * weight


def mix_for_export(original, vocal, backing, song_peak):
    """Fit the edited vocal into the source's headroom without moving the backing."""
    from scipy.ndimage import gaussian_filter1d, minimum_filter1d

    ceiling = .999 / wav_gain(song_peak)
    mixed = mix_edited_segment(original, vocal, backing)
    if float(np.max(np.abs(mixed))) <= ceiling:
        return mixed
    background = mix_edited_segment(original, np.zeros_like(original), backing)
    lead = mixed - background
    margin = ceiling - np.sign(lead) * background
    allowed = np.clip(np.min(margin / np.maximum(abs(lead), 1e-7), axis=1), 0., 1.)
    envelope = minimum_filter1d(allowed, size=round(.009 * SR), mode='nearest')
    envelope = gaussian_filter1d(envelope, .004 * SR, mode='nearest')
    return background + lead * np.minimum(allowed, envelope).astype(lead.dtype)[:, None]

def balance_guided_vocals(vocal, backing):
    vocal_level = active_level(vocal, SR)
    backing_level = active_level(backing, SR)
    # Bring a masked edit forward without changing the accompaniment track.
    gain = np.clip(backing_level / max(vocal_level, 1e-5), 1.0, 10 ** (4 / 20))
    balanced = vocal * gain
    # Skip the presence boost for dry vocals and mixes where the edit is still
    # more than 5 dB below the backing after level matching.
    if len(vocal) < 32 or backing_level <= 1e-5 or vocal_level * gain < backing_level * 10 ** (-5 / 20):
        return balanced

    from scipy.signal import butter, sosfiltfilt

    presence_filter = butter(2, (1250, 5500), btype='bandpass', fs=SR, output='sos')
    presence = sosfiltfilt(presence_filter, balanced, axis=0).astype(balanced.dtype)
    return balanced + presence * (10 ** (2 / 20) - 1)

def limit_guide_transients(vocal, reference):
    ceiling = max(1e-5, float(np.max(np.abs(reference))))
    peaks = np.max(np.abs(vocal), axis=1)
    if np.max(peaks) <= ceiling:
        return vocal

    from scipy.ndimage import gaussian_filter1d, maximum_filter1d

    envelope = maximum_filter1d(peaks, size=round(.006 * SR), mode='nearest')
    gain = ceiling / np.maximum(envelope, ceiling)
    ramp = gaussian_filter1d(gain, sigma=.002 * SR, mode='nearest')
    return vocal * np.minimum(gain, ramp)[:, None]

def follow_vocal_dynamics(vocal, reference):
    from scipy.ndimage import gaussian_filter1d

    hop = SR // 200
    frames = np.arange(0, len(vocal), hop)
    sizes = np.diff(np.r_[frames, len(vocal)])

    def envelope(samples):
        power = np.mean(samples ** 2, axis=1)
        rms = np.add.reduceat(power, frames) / sizes
        return np.sqrt(gaussian_filter1d(rms, sigma=.035 * SR / hop))

    ratio = envelope(reference) / np.maximum(envelope(vocal), .02)
    gain = np.clip(ratio ** .28, .70, 1.22)
    smooth = np.interp(np.arange(len(vocal)), frames + sizes / 2, gain)
    return vocal * smooth.astype(vocal.dtype)[:, None]

def contextual_audio(vocal, segments, index, start, end, new_text, work_dir):
    left, right = start, end
    lines = [new_text]
    if index:
        previous = segments[index - 1]
        preceding = max(0, round(previous['start'] * SR))
        if 0 < start - preceding <= 10 * SR:
            left = preceding
            lines.insert(0, previous['text'].strip())
    if index + 1 < len(segments):
        following = segments[index + 1]
        following_end = min(len(vocal), round(following['end'] * SR))
        if 0 < following_end - end <= 10 * SR:
            right = following_end
            lines.append(following['text'].strip())
    if (left, right) == (start, end):
        return None, None, new_text
    source = work_dir / 'context.wav'
    sf.write(source, vocal[left:right], SR, subtype='FLOAT')
    return source, ((start - left) / SR, (end - left) / SR), '\n'.join(lines)

def prepare_vocals(output, work_dir, original, offset=0, *, match_reference_level=False, native_wave=False):
    if native_wave:
        from math import gcd
        from scipy.signal import resample_poly

        samples, rate = sf.read(output, dtype='float32', always_2d=True)
        factor = gcd(SR, rate)
        samples = resample_poly(samples, SR // factor, rate // factor, axis=0)
        if samples.shape[1] == 1:
            samples = np.repeat(samples, original.shape[1], axis=1)
    else:
        decoded = work_dir / 'decoded.wav'
        decode(output, decoded)
        samples, _ = sf.read(decoded, dtype='float32', always_2d=True)
    candidate = samples[offset:offset + len(original)]
    if len(candidate) < len(original) * .95 or not np.all(np.isfinite(candidate)):
        return None
    level = active_level(candidate, SR)
    reference_level = active_level(original, SR)
    if level < max(1e-5, reference_level * .08):
        return None
    gain = reference_level / level
    if not match_reference_level:
        gain = min(gain, 1.8, .98 / np.max(np.abs(candidate)))
    return fit(candidate * gain, len(original))

def score_vocals(candidate, work_dir, wanted, original_text, language, *, recognizer=None, cached_original_rules=False):
    candidate_path = work_dir / 'candidate.wav'
    peak = np.max(np.abs(candidate))
    if peak > 1:
        candidate = candidate * (.98 / peak)
    sf.write(candidate_path, candidate, SR, subtype='FLOAT')
    if recognizer is None:
        if language == 'ko':
            heard_text = recognize_candidate(candidate_path, language, DEVICE, expected=wanted)
        else:
            heard_text = recognize_candidate(candidate_path, language, DEVICE)
    else:
        heard_text = sung_transcript(recognizer, str(candidate_path), language,
                                    None if cached_original_rules and language != 'ko' else wanted)
    (work_dir / 'candidate.txt').write_text(heard_text, encoding='utf-8')
    return edit_match_score(heard_text, wanted, original_text)

def checked_vocals(output, work_dir, original, wanted, original_text, language, offset=0):
    candidate = prepare_vocals(output, work_dir, original, offset)
    if candidate is None:
        return None, 0.0
    score = score_vocals(candidate, work_dir, wanted, original_text, language)
    return (candidate, score) if score else (None, 0.0)

def choose_english_guide(paths, work_dir, original, backing, wanted, original_text, original_mix=None):
    backing = fit(backing, len(original))
    if original_mix is None:
        original_mix = original + backing
    has_music = active_level(backing, SR) > 1e-5
    ranked = []
    for path in paths:
        # The guide model can output quiet but valid floating-point audio.
        # Match the original vocal level and handle headroom after mixing.
        candidate = prepare_vocals(path, work_dir, original, match_reference_level=True)
        if candidate is None:
            continue
        if path.stem.endswith('-rhythm-clear'):
            candidate = follow_vocal_dynamics(candidate, original)
        if path.stem.endswith(('-rhythm-clear', '-rhythm', '-connected')):
            candidate = limit_guide_transients(candidate, original)
        mixed = mix_edited_segment(original_mix, balance_guided_vocals(candidate, backing), backing)
        score = score_vocals(mixed, work_dir, wanted, original_text, 'en')
        if score == 1.0:
            if not has_music or score_vocals(candidate, work_dir, wanted, original_text, 'en'):
                return candidate
            continue
        ranked.append((score, candidate))

    ranked.sort(key=lambda item: item[0], reverse=True)
    if not has_music:
        return ranked[0][1] if ranked and ranked[0][0] else None
    for _, candidate in ranked:
        if score_vocals(candidate, work_dir, wanted, original_text, 'en'):
            return candidate
    return None


def selected_take(work, label=None):
    path = work / 'selected-take.txt'
    if label is not None:
        path.write_text(label, encoding='utf-8')
    return path.read_text(encoding='utf-8') if path.is_file() else None


def choose_korean_guide(output, original, backing, original_mix, wanted, original_text, *, converting,
                        song_peak):
    from harmonic_vocal import match_diction_level, match_phrase_dynamics, transfer_color
    from korean_guide import KOREAN_TAKES

    recognizer = load_transcriber(DEVICE)
    for kind in KOREAN_TAKES:
        for path in sorted(output.parent.glob(f'{output.stem}-{kind}-*.wav')):
            candidate = prepare_vocals(path, output.parent, original, match_reference_level=True,
                                       native_wave=True)
            if candidate is None:
                continue
            if score_vocals(candidate, output.parent, wanted, original_text, 'ko', recognizer=recognizer) != 1.0:
                continue
            if backing is None:
                selected_take(output.parent, path.stem)
                return candidate
            balanced = balance_guided_vocals(candidate, backing)
            if converting:
                selected_take(output.parent, path.stem)
                return balanced
            source = original_mix if original_mix is not None else original + backing
            accompaniment = korean_accompaniment(source, backing, 'ko')
            forward = match_diction_level(balanced, original, SR)
            colored = transfer_color(forward, original, balanced, SR, strength=.20)
            voiced_color = match_phrase_dynamics(colored, balanced, original, SR)
            voiced_presence = match_phrase_dynamics(forward, balanced, original, SR)
            versions = (
                ('color-dynamics', voiced_color), ('presence-dynamics', voiced_presence),
                ('color', colored), ('presence', forward), ('balanced', balanced),
            )
            for label, version in versions:
                mixed = mix_for_export(source, version, backing, song_peak)
                gain = wav_gain(song_peak)
                if exported_line_matches(mixed, gain, output.parent, wanted, 'ko', recognizer=recognizer,
                                         accompaniment=accompaniment):
                    if score_vocals(version, output.parent, wanted, original_text, 'ko',
                                    recognizer=recognizer) == 1.0:
                        selected_take(output.parent, f'{path.stem}/{label}')
                        return version
    return None


def guided_vocals(original, wanted, original_text, language, work_dir, backing=None, original_mix=None,
                   *, on_singer=None, on_continuous=None, on_recorded=None, on_timed=None, song_peak=0.):
    source, output, text = (work_dir / name for name in ('ref.wav', 'guide.wav', 'guide.txt'))
    sf.write(source, original, SR, subtype='FLOAT')
    text.write_text(wanted, encoding='utf-8')
    original_file = work_dir / 'original-lyrics.txt'
    original_file.write_text(original_text, encoding='utf-8')
    try:
        run(sys.executable, Path(__file__).with_name('korean_guide.py'),
            source, output, text, GUIDE_MODELS, language, original_file)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        print(f'발음 보정 실패 ({language}): {type(exc).__name__}', file=sys.stderr, flush=True)
        return None
    if language == 'ko':
        return choose_korean_guide(output, original, backing, original_mix, wanted, original_text,
                                   converting=on_continuous is not None, song_peak=song_peak)
    continuous = output.with_stem(output.stem + '-continuous')
    if on_continuous is not None and continuous.is_file():
        guide = prepare_vocals(continuous, work_dir, original, match_reference_level=True)
        if guide is not None and score_vocals(guide, work_dir, wanted, original_text, language) == 1.0:
            on_continuous(guide)
    rhythm = output.with_stem(output.stem + '-rhythm-clear')
    if on_timed is not None and rhythm.is_file():
        aligned = prepare_vocals(rhythm, work_dir, original, match_reference_level=True)
        if aligned is not None:
            on_timed(aligned)
    paired = output.with_stem(output.stem + '-paired')
    singer = output.with_stem(output.stem + '-singer')
    if singer.is_file():
        recorded = prepare_vocals(singer, work_dir, original, match_reference_level=True)
        if recorded is not None:
            recorded = limit_guide_transients(follow_vocal_dynamics(recorded, original), original)
            if on_recorded is not None:
                on_recorded(recorded)
            checks = [recorded]
            if backing is not None and active_level(backing, SR) > 1e-5:
                source_mix = original_mix if original_mix is not None else original + backing
                mixed = mix_edited_segment(source_mix, balance_guided_vocals(recorded, backing), backing)
                checks.insert(0, mixed)
            if all(score_vocals(take, work_dir, wanted, original_text, language) == 1.0 for take in checks):
                if on_singer is not None:
                    on_singer()
                return recorded
    if paired.is_file() and backing is not None:
        waveform_paths = [output.with_stem(output.stem + '-rhythm-clear'),
                          output.with_stem(output.stem + '-rhythm'),
                          output.with_stem(output.stem + '-connected')]
        waveform_paths.extend(p.with_stem(p.stem + '-wave') for p in (output, paired))
        existing = [p for p in waveform_paths if p.is_file()]
        return choose_english_guide((*existing, output, paired), work_dir, original, backing,
                                    wanted, original_text, original_mix)
    candidate, score = checked_vocals(output, work_dir, original, wanted, original_text, language)
    standard = output.with_stem(output.stem + '-standard')
    if score < 1.0 and standard.is_file():
        backup, backup_score = checked_vocals(standard, work_dir, original, wanted, original_text, language)
        if backup_score > score:
            return backup
    return candidate

def wav_gain(peak):
    return .98 / peak if peak > 1 else 1.0


def korean_accompaniment(original, backing, language):
    if language == 'ko':
        return mix_edited_segment(original, np.zeros_like(original), backing)
    return None


def exported_line_matches(mixed, gain, work, wanted, language, *, recognizer=None, accompaniment=None):
    path = work / 'export-check.wav'
    sf.write(path, mixed * gain, SR, subtype='PCM_16')
    expected = comparable_lyrics(wanted)

    def matches(file):
        if recognizer is None:
            heard = recognize_candidate(file, language, DEVICE, expected=wanted)
        else:
            heard = sung_transcript(recognizer, str(file), language, wanted)
        return comparable_lyrics(heard) == expected

    if matches(path):
        return True
    if language != 'ko' or accompaniment is None:
        return False

    # Audit the Korean lead that is actually in the PCM export when backing
    # confuses transcription. Require it to carry at least as much energy
    # as the backing in the band that carries pronunciation.
    from scipy.signal import butter, sosfiltfilt

    stored, _ = sf.read(path, dtype='float32', always_2d=True)
    background = accompaniment * gain
    lead = stored - background
    band = butter(2, (1050, 5100), btype='bandpass', fs=SR, output='sos')
    lead_level = active_level(sosfiltfilt(band, lead, axis=0), SR)
    background_level = active_level(sosfiltfilt(band, background, axis=0), SR)
    if lead_level < max(.003, background_level):
        return False
    path = work / 'export-lead.wav'
    sf.write(path, lead, SR, subtype='FLOAT')
    return matches(path)


def convert_sung_line(guide, vocals, start, stop, backing, original_mix, wanted, original_text, language, work,
                      *, song_peak, timed_guide=None):
    reference = vocals[start:stop]
    (work / 'language.txt').write_text(language or '')
    sf.write(work / 'guide.wav', guide, SR, subtype='FLOAT')
    sf.write(work / 'reference.wav', reference, SR, subtype='FLOAT')
    for name, context in [('before', vocals[max(0, start - 8 * SR):start]),
                          ('after', vocals[stop:stop + 8 * SR])]:
        if len(context):
            sf.write(work / (name + '.wav'), context, SR, subtype='FLOAT')
    try:
        run(sys.executable, Path(__file__).with_name('convert_singer.py'), SINGER_MODELS, work)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        print(f'가수 음색 변환 실패: {exc}', file=sys.stderr, flush=True)
        return None, '가수 음색 변환 실행 실패'
    takes = json.loads((work / 'takes.json').read_text())
    if not takes:
        return None, '원곡 가수 음색 유사도 확인 실패'
    from singer_reference import FinalVoiceCheck
    from vocal_cleanup import (
        clear_vowels, match_vowel_color, recorded_vowel_excitation, restore_vowels,
        smooth_vowel_cycles, tame_consonant_noise,
    )
    accompaniment = korean_accompaniment(original_mix, backing, language)

    boundaries_path = work / 'singer-boundaries.json'
    boundaries = json.loads(boundaries_path.read_text()) if boundaries_path.is_file() else []
    stops = [0, *boundaries, len(reference)]
    regions = [slice(a, b) for a, b in zip(stops, stops[1:])]
    profiles = [FinalVoiceCheck(SINGER_MODELS, reference[part], guide[part], SR) for part in regions]
    checks = [(part, profile, [other for other in profiles if other is not profile])
              for part, profile in zip(regions, profiles)]
    recognizer = None
    neural_path = work / 'neural.wav'
    if language == 'ko' and neural_path.is_file():
        from harmonic_vocal import match_diction_level, transfer_color

        neural = prepare_vocals(neural_path, work, reference, match_reference_level=True)
        if neural is not None:
            recognizer = load_transcriber(DEVICE)
            forward = match_diction_level(guide, reference, SR)
            # Use the converted spectral color with the intact native
            # pronunciation waveform wherever Korean consonants survive.
            for strength in (.32, .20):
                native = np.concatenate([transfer_color(forward[p], neural[p], guide[p], SR, strength=strength)
                                         for p in regions])
                if not all(profile.improves(native[part], others) for part, profile, others in checks):
                    continue
                if score_vocals(native, work, wanted, original_text, language, recognizer=recognizer) != 1.0:
                    continue
                mixed = mix_for_export(original_mix, native, backing, song_peak)
                gain = wav_gain(song_peak)
                if exported_line_matches(mixed, gain, work, wanted, language, recognizer=recognizer,
                                         accompaniment=accompaniment):
                    selected_take(work, f'neural-color-{strength:g}')
                    return verify_rebuilt_vocal(guide, reference, native, checks, original_mix, backing, song_peak,
                                                work, wanted, original_text, language, recognizer), None
    if 'spectral-diction.wav' in takes:
        takes.remove('spectral-diction.wav')
        takes.insert(0, 'spectral-diction.wav')
    matched_voice = False
    matched_solo = False
    for name in takes:
        candidate = prepare_vocals(work / name, work, reference, match_reference_level=True)
        if candidate is None:
            continue
        candidate = limit_guide_transients(candidate, reference)
        levels = [candidate]
        if active_level(backing, SR) > 1e-5:
            forward = 10 ** (2.5 / 20)
            balanced = balance_guided_vocals(candidate, backing)
            levels.extend([candidate * forward, balanced * forward, balanced * 10 ** (4 / 20)])
        for take in levels:
            # Keep the smoothing windows within their original singer's turn.
            periodic = np.concatenate([smooth_vowel_cycles(take[part], guide[part], reference[part], SR)
                                       for part in regions])
            colored = np.concatenate([match_vowel_color(periodic[part], guide[part], reference[part], SR)
                                      for part in regions])
            restored = np.concatenate([restore_vowels(colored[part], guide[part], reference[part], SR)
                                       for part in regions])
            recorded = np.concatenate([recorded_vowel_excitation(restored[part], guide[part], reference[part], SR)
                                       for part in regions])
            focused = tame_consonant_noise(recorded, guide, SR)
            tamed = tame_consonant_noise(restored, guide, SR)
            cleaned = clear_vowels(take, guide, reference, SR)
            reference_level = active_level(reference, SR)
            contour = reference * (active_level(take, SR) / max(reference_level, 1e-5))
            phrased = follow_vocal_dynamics(take, contour)
            for version in (focused, tamed, restored, colored, periodic, cleaned, phrased, take):
                if not all(check.improves(version[part], others) for part, check, others in checks):
                    continue
                matched_voice = True
                if recognizer is None:
                    recognizer = load_transcriber(DEVICE)
                if score_vocals(version, work, wanted, original_text, language, recognizer=recognizer) != 1.0:
                    continue
                matched_solo = True
                mixed = mix_for_export(original_mix, version, backing, song_peak)
                gain = wav_gain(song_peak)
                if not exported_line_matches(mixed, gain, work, wanted, language, recognizer=recognizer,
                                             accompaniment=accompaniment):
                    continue
                selected_take(work, name)
                improved = verify_rebuilt_vocal(
                    timed_guide if timed_guide is not None else guide, reference, version,
                    checks, original_mix, backing, song_peak, work, wanted, original_text, language, recognizer,
                )
                return improved, None
    if not matched_voice:
        return None, '원곡 가수 음색 확인 실패'
    if not matched_solo:
        return None, '변환된 보컬에서 수정 가사 확인 실패'
    return None, '반주와 합친 결과에서 수정 가사 확인 실패'

def verify_rebuilt_vocal(guide, reference, verified, checks, original_mix, backing, song_peak,
                         work, wanted, original_text, language, recognizer):
    from harmonic_vocal import match_phrase_dynamics, rebuild_clean_vocal, restore_vowel_projection
    from phrase_detail import ends_in_open_hangul, retain_vowel_resonance, sustain_final_vowel

    def shape(part, expressive, *, align_edges=False):
        aligned, original, tone = guide[part], reference[part], verified[part]
        voiced = rebuild_clean_vocal(aligned, original, tone, SR, color_strength=.54, expressive=expressive,
                                    align_edges=align_edges)
        phrased = match_phrase_dynamics(voiced, aligned, original, SR)
        return restore_vowel_projection(phrased, aligned, original, SR, expressive=expressive)

    def candidates():
        if language == 'en':
            yield 'settled-vowel-edges', np.concatenate([shape(part, True, align_edges=True)
                                                        for part, _, _ in checks])
        for label, expressive in (('expressive', True), ('steady', False)):
            yield label, np.concatenate([shape(part, expressive) for part, _, _ in checks])
        candidate = np.concatenate([rebuild_clean_vocal(guide[part], reference[part], verified[part], SR)
                                    for part, _, _ in checks])
        yield 'phrased', np.concatenate([match_phrase_dynamics(candidate[part], guide[part], reference[part], SR)
                                         for part, _, _ in checks])
        yield 'reconstructed', candidate

    def detailed_candidates():
        for label, version in candidates():
            if language == 'ko' and ends_in_open_hangul(wanted):
                part = checks[-1][0]
                last = version[part]
                held, end = sustain_final_vowel(last, guide[part], reference[part], SR)
                if held is not last:
                    adjusted = version.copy()
                    adjusted[part] = held
                    yield f'{label}/final-vowel', adjusted, (part.start or 0) + end
            elif language == 'en':
                adjusted = np.concatenate([retain_vowel_resonance(version[part], guide[part], SR)
                                           for part, _, _ in checks])
                if not np.array_equal(adjusted, version):
                    yield f'{label}/vowel-resonance', adjusted, len(version)
            yield label, version, len(version)

    for label, version, limit in detailed_candidates():
        if not all(check.improves(version[part], others) for part, check, others in checks):
            continue
        if score_vocals(version, work, wanted, original_text, language, recognizer=recognizer) != 1.0:
            continue
        mixed = mix_for_export(original_mix[:limit], version[:limit], backing[:limit], song_peak)
        gain = wav_gain(song_peak)
        accompaniment = korean_accompaniment(original_mix[:limit], backing[:limit], language)
        if exported_line_matches(mixed, gain, work, wanted, language, recognizer=recognizer,
                                 accompaniment=accompaniment):
            base = selected_take(work)
            selected_take(work, f'{base}/{label}' if base else label)
            if limit < len(version):
                (work / 'retained-tail-sample.txt').write_text(str(limit), encoding='utf-8')
            return version
    return verified


def recover_recorded_vocal(vocal, reference, backing, original_mix, work, wanted, original_text, language,
                           song_peak, *, rebuild_from_reference=False):
    from singer_reference import FinalVoiceCheck, singer_boundaries
    from vocal_cleanup import match_vowel_color, restore_vowels, smooth_vowel_cycles, tame_consonant_noise

    voice = FinalVoiceCheck(SINGER_MODELS, reference, vocal, SR)
    if singer_boundaries(reference, SR, voice.profiles):
        return None
    recognizer = load_transcriber(DEVICE)
    accompaniment = korean_accompaniment(original_mix, backing, language)
    if rebuild_from_reference:
        from harmonic_vocal import (match_diction_level, match_phrase_dynamics, rebuild_clean_vocal,
                                    restore_vowel_projection, transfer_color)

        forward = match_diction_level(vocal, reference, SR)
        pronounced = transfer_color(forward, reference, vocal, SR, strength=.20)
        rebuilt = rebuild_clean_vocal(vocal, reference, reference, SR, color_strength=.48, expressive=True)
        phrased = match_phrase_dynamics(rebuilt, vocal, reference, SR)
        focused = restore_vowel_projection(phrased, vocal, reference, SR, expressive=True)
        versions = (focused, pronounced, forward, phrased, rebuilt)
    else:
        smoothed = smooth_vowel_cycles(vocal, vocal, reference, SR)
        colored = match_vowel_color(smoothed, vocal, reference, SR)
        restored = restore_vowels(colored, vocal, reference, SR)
        focused = tame_consonant_noise(restored, vocal, SR)
        versions = (focused, restored, colored, smoothed, vocal)
    for version in versions:
        if rebuild_from_reference and not voice.improves(version):
            continue
        if score_vocals(version, work, wanted, original_text, language, recognizer=recognizer) != 1.0:
            continue
        mixed = mix_for_export(original_mix, version, backing, song_peak)
        gain = wav_gain(song_peak)
        if exported_line_matches(mixed, gain, work, wanted, language, recognizer=recognizer,
                                 accompaniment=accompaniment):
            return version
    return None


def verified_ace_vocals(editor, vocal, segments, index, start, end,
                        new_text, language, work_dir, failure_log, on_retry):
    old = vocal[start:end]
    reference = work_dir / 'ref.wav'
    sf.write(reference, old, SR, subtype='FLOAT')
    failure = None
    for retry in (False, True):
        source, window, lyrics = None, None, new_text
        if retry:
            on_retry()
            if failure is None:
                source, window, lyrics = contextual_audio(vocal, segments, index, start, end,
                                                          new_text, work_dir)
        attempt_dir = work_dir / ('retry' if retry else 'first')
        attempt_dir.mkdir()
        try:
            out = edit_vocals(editor, reference, attempt_dir, lyrics, language,
                              source=source, window=window, retry=retry, compact=failure is not None)
        except SynthesisFailure as exc:
            failure = str(exc)
            shutil.copyfile(exc.log_path, failure_log)
            print(f'보컬 합성 {index + 1}번 구간: {exc} 로그: {failure_log}', file=sys.stderr, flush=True)
            continue
        failure = None
        offset = round(window[0] * SR) if window else 0
        candidate, _ = checked_vocals(out, attempt_dir, old, new_text, segments[index]['text'],
                                      language, offset)
        if candidate is not None:
            return candidate, None
    return None, failure

def experimental_line(d, index, old, backing, original_mix, original_text, wanted, language, song_peak, cache):
    """Compare new local-model outputs; never silently accept a failed edit."""
    root = d / 'experimental' / f'{index + 1:04d}'
    root.mkdir(parents=True, exist_ok=True)
    ranked = []
    report = []
    guide = experimental.guide_path(index + 1)
    reference_curve = None
    if ('soulx' in experimental.candidates() and guide is None and
            os.getenv('LYRIC_EXPERIMENTAL_LEGACY_GUIDE') == '1' and
            has_pronunciation_guide('ko' if HANGUL.search(original_text) else language, language)):
        try:
            with tempfile.TemporaryDirectory(dir=root) as td:
                guide = guided_vocals(old, wanted, original_text, language, Path(td))
        except Exception as exc:
            report.append({'engine': 'legacy-guide', 'error': str(exc)[:500]})
    for engine in experimental.candidates():
        if engine == 'soulx' and guide is None:
            report.append({'engine': engine, 'error': 'No rendered singing guide for this segment'})
            continue
        for seed in ((42, 73, 109, 151) if engine == 'vevo2' else (42, 73)):
            work = root / f'{engine}-{seed}'
            work.mkdir(exist_ok=True)
            result = {'engine': engine, 'seed': seed}
            report.append(result)
            try:
                recognizer = None
                if experimental.memory_low():
                    cache.pop('recognizer', None)
                    experimental.close_workers()
                update(d, message=f'{index + 1}번 구간 · {engine} 보컬 합성 (시도 {seed})')
                started = time.monotonic()
                out = experimental.generate(engine, old, SR, original_text, wanted, work, guide, seed)
                result['synthesis_seconds'] = round(time.monotonic() - started, 3)
                update(d, message=f'{index + 1}번 구간 · 음정 및 가사 검사')
                started = time.monotonic()
                if experimental.memory_low():
                    experimental.close_workers()
                    cache.pop('recognizer', None)
                decoded = work / 'raw-44100.wav'
                decode(out, decoded)
                ratio = sf.info(decoded).frames / len(old)
                result['duration_ratio'] = ratio
                if not .90 <= ratio <= 1.10:
                    result['error'] = 'Duration mismatch'
                    continue
                if abs(ratio - 1) > .005:
                    aligned = work / 'aligned.wav'
                    run('ffmpeg', '-nostdin', '-v', 'error', '-y', '-i', decoded,
                        '-af', f'atempo={ratio:.8f}', '-c:a', 'pcm_f32le', aligned)
                else:
                    aligned = decoded
                candidate = prepare_vocals(aligned, work, old, match_reference_level=True, native_wave=True)
                if candidate is None:
                    result['error'] = 'Missing or invalid vocals'
                    continue
                if reference_curve is None:
                    reference_curve = experimental.pitch_curve(old, SR)
                sf.write(work / 'candidate.wav', candidate, SR, subtype='FLOAT')
                shifted, shift_ms = experimental.align_small_offset(candidate, old, SR, reference_curve)
                variants = [('original', candidate, 0)]
                if shifted is not None:
                    variants.insert(0, ('timing-adjusted', shifted, shift_ms))
                result['variants'] = []
                if (experimental.reuse_enabled() and 'recognizer' not in cache and
                        not experimental.memory_low(2048)):
                    try:
                        cache['recognizer'] = load_transcriber(DEVICE)
                    except Exception as exc:
                        print(f'ASR cache unavailable: {exc}', file=sys.stderr, flush=True)
                recognizer = cache.get('recognizer')
                accepted = False
                for label, version, offset in variants:
                    vw = work / label
                    vw.mkdir(exist_ok=True)
                    detail = {'variant': label, 'timing_shift_ms': offset}
                    result['variants'].append(detail)
                    coverage, cents = experimental.pitch_quality(version, old, SR, reference_curve=reference_curve)
                    detail['voiced_coverage'] = coverage
                    detail['median_pitch_error_cents'] = cents if np.isfinite(cents) else None
                    if coverage < .75 or cents > 100:
                        detail['error'] = 'Pitch or voiced coverage mismatch'
                        continue
                    lyric_score = score_vocals(version, vw, wanted, original_text, language,
                                               recognizer=recognizer, cached_original_rules=True)
                    detail['lyric_score'] = float(lyric_score)
                    detail['recognized_lyrics'] = (vw / 'candidate.txt').read_text(encoding='utf-8')
                    if label == 'original':
                        (work / 'candidate.txt').write_text(detail['recognized_lyrics'], encoding='utf-8')
                    if lyric_score != 1.0:
                        detail['error'] = 'Changed lyrics not verified'
                        continue
                    mixed = mix_for_export(original_mix, version, backing, song_peak)
                    if not exported_line_matches(mixed, wav_gain(song_peak), vw, wanted, language,
                                                 recognizer=recognizer,
                                                 accompaniment=korean_accompaniment(original_mix, backing, language)):
                        detail['error'] = 'Lyrics not verified in final mix'
                        continue
                    result.update(detail)
                    result['validation_seconds'] = round(time.monotonic() - started, 3)
                    result['accepted'] = True
                    ranked.append((cents, -coverage, engine, seed, version))
                    accepted = True
                    break
                if accepted:
                    break
                result['error'] = 'No variant passed original quality thresholds'
            except Exception as exc:
                        print(f'ASR cache unavailable: {exc}', file=sys.stderr, flush=True)
                recognizer = cache.get('recognizer')
                lyric_score = score_vocals(candidate, work, wanted, original_text, language,
                                           recognizer=recognizer, cached_original_rules=True)
                result['lyric_score'] = float(lyric_score)
                if lyric_score != 1.0:
                    result['error'] = 'Changed lyrics not verified'
                    continue
                mixed = mix_for_export(original_mix, candidate, backing, song_peak)
                if not exported_line_matches(mixed, wav_gain(song_peak), work, wanted, language,
                                             recognizer=recognizer,
                                             accompaniment=korean_accompaniment(original_mix, backing, language)):
                    result['error'] = 'Lyrics not verified in final mix'
                    continue
                result['validation_seconds'] = round(time.monotonic() - started, 3)
                result['accepted'] = True
                ranked.append((cents, -coverage, engine, seed, candidate))
                break
            except Exception as exc:
                result['error'] = f'{type(exc).__name__}: {exc}'[:500]
    (root / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    if not ranked:
        return None, None
    cents, coverage, engine, seed, candidate = min(ranked, key=lambda x: x[:4])
    return candidate, f'{engine}-{seed}'


def render_worker(d,lyrics):
    s=state(d); update(d,state='rendering',progress=5,message='변경된 가사 비교')
    vocal,_=sf.read(d/'vocals.wav',dtype='float32',always_2d=True); inst,_=sf.read(d/'instrumental.wav',dtype='float32',always_2d=True)
    segments = s['segments']
    changes = [(i, text.strip()) for i, text in enumerate(lyrics)
               if comparable_lyrics(segments[i]['text']) != comparable_lyrics(text)
               or (not text.strip() and segments[i]['text'].strip())]
    if s['mode']=='mix':
        edited,_=sf.read(d/'original.wav',dtype='float32',always_2d=True)
        vocal, inst = restore_stem_levels(edited, vocal, inst)
    else:
        edited = fit(inst, max(len(vocal), len(inst)))
        edited[:len(vocal)] += vocal
    editor = find_editor() if changes else None
    failed_segments = []
    guided_segments = []
    singer_segments = []
    converted_segments = []
    recorded_fallback_segments = []
    selected_takes = {}
    retained_tail_samples = {}
    song_peak = float(np.max(np.abs(edited)))
    peak_gain = wav_gain(song_peak)
    last_failure = None
    applied_lyrics = list(lyrics)
    experimental_cache = {}
    for i,(index,new) in enumerate(changes):
        new = new.strip()
        seg = segments[index]
        a=max(0,round(seg['start']*SR));b=min(len(vocal),len(edited),round(seg['end']*SR));n=b-a
        if n<=0: continue
        backing = fit(inst[a:b], n)
        old=vocal[a:b]; update(d,progress=10+int(80*i/max(1,len(changes))),message=f'변경 구간 {i+1}/{len(changes)} 합성 중')
        source_language, language = edit_languages(seg['text'], new, s.get('language'))
        background = mix_edited_segment(edited[a:b], np.zeros_like(old), backing)
        if float(np.max(np.abs(background))) * peak_gain >= 1.:
            failed_segments.append(index + 1)
            applied_lyrics[index] = seg['text']
            last_failure = '반주 음량을 유지하면 WAV의 최대치를 초과합니다'
            continue
        if new and experimental.mode():
            update(d, message=f'변경 구간 {i+1}/{len(changes)} 새 엔진 비교 중')
            candidate, choice = experimental_line(d, index, old, backing, edited[a:b], seg['text'], new, language, song_peak, experimental_cache)
            if candidate is None:
                failed_segments.append(index + 1)
                applied_lyrics[index] = seg['text']
                last_failure = '새 엔진 가사·음정 검증 실패 (experimental/ 구간별 report.json 참조)'
                continue
            selected_takes[index + 1] = choice
            edited[a:b] = mix_for_export(edited[a:b], candidate, backing, song_peak)
            continue
        replacement = None
        choice = None
        edit_length = n
        used_guide = False
        used_singer = []
        continuous_guides = []
        recorded_guides = []
        timed_guides = []
        if new and has_pronunciation_guide(source_language, language):
            update(d, message=f'변경 구간 {i+1}/{len(changes)} 발음 보정 중')
            with tempfile.TemporaryDirectory(dir=d) as td:
                replacement = guided_vocals(old, new, seg['text'], language, Path(td), backing,
                                            edited[a:b], on_singer=lambda: used_singer.append(index + 1),
                                            on_continuous=continuous_guides.append if SINGER_MODELS else None,
                                            on_recorded=recorded_guides.append if SINGER_MODELS else None,
                                            on_timed=timed_guides.append if SINGER_MODELS else None,
                                            song_peak=song_peak)
                choice = selected_take(Path(td))
            if replacement is None and recorded_guides:
                replacement = recorded_guides[0]
            if replacement is not None:
                if language != 'ko':
                    replacement = balance_guided_vocals(replacement, backing)
                used_guide = True
        if replacement is None and not continuous_guides and new and editor is not None:
            def on_retry():
                update(d, message=f'변경 구간 {i+1}/{len(changes)} 다시 합성 중')
            with tempfile.TemporaryDirectory(dir=d) as td:
                replacement, failure = verified_ace_vocals(
                    editor, vocal, segments, index, a, b, new, language,
                    Path(td), d / 'synthesis-error.log', on_retry,
                )
            if replacement is None:
                failed_segments.append(index + 1)
                applied_lyrics[index] = seg['text']
                if failure:
                    last_failure = failure
                continue
        elif replacement is None and not continuous_guides and new and (
                language == 'ko' or not (MODEL / 'infer_api.py').is_file()):
            failed_segments.append(index + 1)
            applied_lyrics[index] = seg['text']
            last_failure = '한국어 수정 가사 확인 실패' if language == 'ko' else '수정 가사를 합성하지 못했습니다'
            continue
        elif replacement is None and not continuous_guides and new:
            with tempfile.TemporaryDirectory(dir=d) as td:
                td=Path(td); ref=td/'ref.wav'; out=td/'out.wav'; decoded=td/'decoded.wav';sf.write(ref,old,SR,subtype='FLOAT')
                run(PY,MODEL/'infer_api.py','--ref_audio',ref,'--melody_audio',ref,'--ref_text',seg['text'].replace('|',' '),'--target_text',new,'--output',out,cwd=MODEL)
                decode(out,decoded); replacement,_=sf.read(decoded,dtype='float32',always_2d=True)
                # Match segment duration with a pitch-preserving tempo adjustment.
                ratio=len(replacement)/n
                if not .5<=ratio<=2: raise ValueError('합성 구간 길이 차이가 너무 큽니다. 가사를 짧게 조정하세요.')
                if abs(ratio-1)>.015:
                    adjusted=td/'fit.wav';run('ffmpeg','-nostdin','-v','error','-y','-i',decoded,'-af',f'atempo={ratio:.8f}','-c:a','pcm_f32le',adjusted); replacement,_=sf.read(adjusted,dtype='float32',always_2d=True)
                replacement=fit(replacement,n)
        elif not new:
            replacement=np.zeros_like(old)
        if SINGER_MODELS and new:
            update(d, message=f'변경 구간 {i+1}/{len(changes)} 원곡 가수 음색으로 변환 중')
            recorded = balance_guided_vocals(recorded_guides[0], backing) if recorded_guides else None
            conversion_guides = [guide for guide in (*continuous_guides, replacement) if guide is not None]
            for guide in conversion_guides:
                with tempfile.TemporaryDirectory(dir=d) as td:
                    replacement, failure = convert_sung_line(
                        guide, vocal, a, b, backing, edited[a:b], new, seg['text'], language, Path(td),
                        song_peak=song_peak, timed_guide=timed_guides[0] if timed_guides else None)
                    if replacement is not None:
                        choice = selected_take(Path(td)) or 'singer-conversion'
                        retained = Path(td) / 'retained-tail-sample.txt'
                        if retained.is_file():
                            edit_length = int(retained.read_text(encoding='utf-8'))
                if replacement is not None:
                    break
            if replacement is None and recorded is not None:
                update(d, message=f'변경 구간 {i+1}/{len(changes)} 원곡 보컬 기반 후보 검사 중')
                with tempfile.TemporaryDirectory(dir=d) as td:
                    replacement = recover_recorded_vocal(
                        recorded, old, backing, edited[a:b], Path(td), new, seg['text'], language, song_peak)
                if replacement is not None:
                    choice = 'recorded-vocal'
                    recorded_fallback_segments.append(index + 1)
                    if not used_singer:
                        used_singer.append(index + 1)
                    used_guide = True
            elif replacement is not None:
                converted_segments.append(index + 1)
            if replacement is None and language == 'ko' and used_guide and conversion_guides:
                with tempfile.TemporaryDirectory(dir=d) as td:
                    replacement = recover_recorded_vocal(
                        conversion_guides[0], old, backing, edited[a:b], Path(td), new, seg['text'], language,
                        song_peak, rebuild_from_reference=True,
                    )
                if replacement is not None:
                    choice = 'reference-colored-native-vocal'
                    recorded_fallback_segments.append(index + 1)
            if replacement is None:
                failed_segments.append(index + 1)
                applied_lyrics[index] = seg['text']
                last_failure = failure
                continue
        if used_guide:
            guided_segments.append(index + 1)
            singer_segments.extend(used_singer)
        selected_takes[index + 1] = choice or ('guide' if used_guide else ('editor' if new else 'mute'))
        if edit_length < n:
            retained_tail_samples[index + 1] = edit_length
        limit = a + edit_length
        edited[a:limit] = mix_for_export(edited[a:limit], replacement[:edit_length],
                                         backing[:edit_length], song_peak)
    if experimental.mode() and changes and len(failed_segments) == len(changes):
        update(d, state='error', progress=100, message='모든 변경 구간 검증 실패 · 개사 결과 없음',
               edited_lyrics=lyrics, applied_lyrics=applied_lyrics, failed_segments=failed_segments,
               selected_takes=selected_takes)
        return
    update(d,progress=95,message='원곡 반주와 합성 및 WAV 저장')
    if peak_gain < 1:
        edited *= peak_gain
    temp = d / 'result.tmp.wav'
    sf.write(temp, edited, SR, subtype='PCM_16')
    temp.replace(d / 'result.wav')
    message = '생성 완료'
    if failed_segments:
        indices = ', '.join(str(index) for index in failed_segments[:5])
        more = f' 외 {len(failed_segments) - 5}개' if len(failed_segments) > 5 else ''
        message = f'{indices}번{more} 수정 실패 · 해당 구간 원본 유지'
        message += f' ({last_failure})' if last_failure else ' (수정 가사 확인 실패)'
    if guided_segments:
        message += f' · 발음 보정 {len(guided_segments)}구간'
    if converted_segments:
        message += f' · 가수 음색 변환 {len(converted_segments)}구간'
    if recorded_fallback_segments:
        message += f' · 원곡 보컬 기반 복구 {len(recorded_fallback_segments)}구간'
    elif singer_segments and not converted_segments:
        message += f' · 원곡 음색 반영 {len(singer_segments)}구간'
    if peak_gain < 1:
        message += f' (클리핑 방지를 위해 볼륨 {20 * np.log10(peak_gain):.1f} dB 조정)'
    update(d, state='done', progress=100, message=message, edited_lyrics=lyrics,
           applied_lyrics=applied_lyrics, failed_segments=failed_segments,
           guided_segments=guided_segments, singer_segments=singer_segments,
           converted_segments=converted_segments, recorded_fallback_segments=recorded_fallback_segments,
           selected_takes=selected_takes, retained_tail_samples=retained_tail_samples)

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
