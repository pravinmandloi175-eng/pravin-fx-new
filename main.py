import os, uuid, json, math, random, shutil, subprocess, threading, time, re
from pathlib import Path
from typing import List, Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
import imageio_ffmpeg

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'jobs'
DATA.mkdir(exist_ok=True)
app = FastAPI(title='PRAVIN FX AI Beat Editor', version='1.0.0')
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['*'], allow_headers=['*'])
JOBS = {}
LOCK = threading.Lock()


def run(cmd):
    command = list(cmd)
    if command and command[0] == 'ffmpeg':
        command[0] = FFMPEG
    p = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode:
        raise RuntimeError(p.stderr[-2500:] or 'FFmpeg command failed')
    return p.stdout


def probe(path):
    # imageio-ffmpeg ships a platform-matched FFmpeg binary, so this does not
    # depend on a separate system ffprobe installation on the Render host.
    p = subprocess.run(
        [FFMPEG, '-hide_banner', '-i', str(path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    info = (p.stderr or '') + '\n' + (p.stdout or '')
    duration_match = re.search(r'Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)', info)
    if not duration_match:
        raise RuntimeError(f"Could not read media duration for {Path(path).name}: {info[-1200:]}")
    hours, minutes, seconds = duration_match.groups()
    duration = int(hours) * 3600 + int(minutes) * 60 + float(seconds)

    video_line = next(
        (line for line in info.splitlines() if 'Stream #' in line and 'Video:' in line),
        ''
    )
    video = {}
    if video_line:
        dimensions = re.search(r'\b(\d{2,5})x(\d{2,5})\b', video_line)
        fps = re.search(r'(\d+(?:\.\d+)?)\s*fps', video_line)
        if dimensions:
            video['width'] = int(dimensions.group(1))
            video['height'] = int(dimensions.group(2))
        if fps:
            video['fps'] = float(fps.group(1))
    return duration, video


def detect_beats(audio_path):
    # librosa gives onset-strength beat tracking; fallback is an energy-flux detector.
    try:
        import librosa
        y, sr = librosa.load(str(audio_path), sr=22050, mono=True)
        tempo, frames = librosa.beat.beat_track(y=y, sr=sr, units='frames')
        times = librosa.frames_to_time(frames, sr=sr).tolist()
        tempo = float(tempo[0] if hasattr(tempo, '__len__') else tempo)
        if len(times) >= 4:
            return tempo, times, 'librosa'
    except Exception:
        pass
    import numpy as np
    # Lightweight spectral-flux fallback using ffmpeg-decoded mono PCM.
    raw = subprocess.check_output([FFMPEG,'-v','error','-i',str(audio_path),'-ac','1','-ar','11025','-f','f32le','-'], stderr=subprocess.DEVNULL)
    y=np.frombuffer(raw,dtype=np.float32)
    hop=256; size=1024
    if len(y)<size*3: return 120.0, [0.0], 'fallback'
    frames=[]
    for pos in range(0,len(y)-size,hop):
        spec=np.abs(np.fft.rfft(y[pos:pos+size]*np.hanning(size)))
        frames.append(spec)
    flux=np.maximum(0,np.diff(np.array(frames),axis=0)).sum(axis=1)
    smooth=np.convolve(flux,np.ones(5)/5,mode='same')
    threshold=np.mean(smooth)+0.7*np.std(smooth)
    candidates=[]
    last=-999
    for i,v in enumerate(smooth):
        if v>threshold and i-last>int(0.22*11025/hop):
            candidates.append(i*hop/11025); last=i
    intervals=np.diff(candidates)
    intervals=intervals[(intervals>.25)&(intervals<1.2)]
    bpm=60/float(np.median(intervals)) if len(intervals) else 120
    bpm=max(60,min(180,bpm))
    if len(candidates)<3:
        step=60/bpm; candidates=[i*step for i in range(int((len(y)/11025)/step)+1)]
    return bpm,candidates,'fallback'


def render_job(job_id, clip_paths, music_path, aspect, quality, intensity):
    job=JOBS[job_id]; work=DATA/job_id; out=work/'pravinfxx_beat_edit.mp4'
    try:
        job.update(status='analyzing',progress=5,message='Analyzing music beats…')
        music_duration,_=probe(music_path)
        bpm, beats, detector=detect_beats(music_path)
        # Quantize edits to every 1, 2 or 4 beats according to intensity.
        beats=[t for t in beats if 0 <= t < music_duration]
        if not beats or beats[0]>.15: beats=[0.0]+beats
        stride={'high':1,'medium':2,'low':4}.get(intensity,'2')
        stride=int(stride)
        cuts=[beats[i] for i in range(0,len(beats),stride)]
        if not cuts or cuts[0]!=0: cuts=[0.0]+cuts
        cuts.append(music_duration)
        cuts=sorted(set(cuts))
        durations=[cuts[i+1]-cuts[i] for i in range(len(cuts)-1) if cuts[i+1]-cuts[i]>.12]
        if not durations: durations=[music_duration]
        job.update(bpm=round(bpm,1),beats=len(beats),detector=detector,progress=12,message=f'Found {len(beats)} beats at about {bpm:.0f} BPM. Building cuts…')
        meta=[probe(p)[0] for p in clip_paths]
        segments=[]; total=len(durations)
        base=2160 if quality=='4k' else 1080
        target_size=f'{base}:{base*16//9}' if aspect=='9:16' else (f'{base*16//9}:{base}' if aspect=='16:9' else f'{base}:{base}')
        preset='veryfast' if quality=='1080p' else 'fast'
        crf='20' if quality=='1080p' else '17'
        encoder_check = subprocess.run(
            [FFMPEG, '-hide_banner', '-encoders'],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        encoder_list = (encoder_check.stdout or '') + (encoder_check.stderr or '')
        if 'libx264' in encoder_list:
            video_codec_args = ['-c:v', 'libx264', '-preset', preset, '-crf', crf]
        else:
            # Compatibility fallback for bundled builds without the x264 encoder.
            video_codec_args = ['-c:v', 'mpeg4', '-q:v', '4']
        for idx,dur in enumerate(durations):
            src=clip_paths[idx%len(clip_paths)]; srcdur=meta[idx%len(meta)]
            # Strong downbeats get a tasteful 0.65x slow-motion treatment.
            slow=(idx%4==0 and dur>=0.7)
            speed=0.65 if slow else 1.0
            source_need=max(.15,dur*speed)
            max_start=max(0,srcdur-source_need-0.03)
            start=random.uniform(0,max_start) if max_start>0 else 0
            seg=work/f'seg_{idx:04d}.mp4'; segments.append(seg)
            vf=f"setpts=PTS/{speed},scale={target_size}:force_original_aspect_ratio=increase,crop={target_size},fps=30,tpad=stop_mode=clone:stop_duration={dur+0.5},trim=duration={dur},setpts=PTS-STARTPTS"
            run(['ffmpeg','-y','-v','error','-ss',f'{start:.3f}','-i',str(src),'-an','-vf',vf,'-t',f'{dur:.3f}',*video_codec_args,'-pix_fmt','yuv420p',str(seg)])
            job.update(progress=12+int(70*(idx+1)/total),message=f'Creating beat-synced clips {idx+1}/{total}…')
        concat=work/'concat.txt'
        concat.write_text('\n'.join("file '"+p.name+"'" for p in segments),encoding='utf-8')
        silent=work/'picture.mp4'
        run(['ffmpeg','-y','-v','error','-f','concat','-safe','0','-i',str(concat),'-c','copy',str(silent)])
        job.update(progress=88,message='Mixing original music and exporting MP4…')
        run(['ffmpeg','-y','-v','error','-i',str(silent),'-i',str(music_path),'-map','0:v:0','-map','1:a:0','-c:v','copy','-c:a','aac','-b:a','192k','-shortest','-movflags','+faststart',str(out)])
        job.update(status='done',progress=100,message='Export complete',download=f'/api/download/{job_id}')
    except Exception as e:
        job.update(status='error',message=str(e)[-1800:])


@app.get("/")
def home():
    return FileResponse(ROOT / "index.html")


@app.get('/api/health')
def health():
    try:
        version_line = subprocess.run(
            [FFMPEG, '-version'], stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, check=True
        ).stdout.splitlines()[0]
        encoders = subprocess.run(
            [FFMPEG, '-hide_banner', '-encoders'],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, check=True
        )
        encoder_text = (encoders.stdout or '') + (encoders.stderr or '')
        return {
            'ok': True,
            'ffmpeg': True,
            'ffmpeg_version': version_line,
            'h264_encoder': 'libx264' in encoder_text
        }
    except Exception as exc:
        return {'ok': False, 'ffmpeg': False, 'error': str(exc)[:500]}

@app.post('/api/create')
async def create_job(background_tasks: BackgroundTasks, clips: List[UploadFile]=File(...), music: UploadFile=File(...), aspect: str=Form('9:16'), quality: str=Form('1080p'), intensity: str=Form('medium')):
    if not clips: raise HTTPException(400,'Upload at least one video clip.')
    if aspect not in ['9:16','16:9','1:1']: raise HTTPException(400,'Unsupported aspect ratio.')
    job_id=uuid.uuid4().hex[:12]; work=DATA/job_id; work.mkdir()
    clip_paths=[]
    for i,f in enumerate(clips):
        ext=Path(f.filename or 'clip.mp4').suffix.lower() or '.mp4'
        if ext not in ['.mp4','.mov','.m4v','.mkv','.webm','.avi']: raise HTTPException(400,'Unsupported video format.')
        p=work/f'clip_{i:03d}{ext}'; p.write_bytes(await f.read()); clip_paths.append(p)
    mext=Path(music.filename or 'music.mp3').suffix.lower() or '.mp3'
    if mext not in ['.mp3','.wav','.m4a','.aac','.ogg','.flac']: raise HTTPException(400,'Unsupported audio format.')
    music_path=work/f'music{mext}'; music_path.write_bytes(await music.read())
    JOBS[job_id]={'status':'queued','progress':0,'message':'Queued for rendering'}
    background_tasks.add_task(render_job,job_id,clip_paths,music_path,aspect,quality,intensity)
    return {'job_id':job_id}

@app.get('/api/status/{job_id}')
def status(job_id:str):
    if job_id not in JOBS: raise HTTPException(404,'Job not found')
    return JOBS[job_id]

@app.get('/api/download/{job_id}')
def download(job_id:str):
    p=DATA/job_id/'pravinfxx_beat_edit.mp4'
    if job_id not in JOBS or not p.exists(): raise HTTPException(404,'Export is not ready')
    return FileResponse(p,media_type='video/mp4',filename='PRAVIN_FX_Beat_Sync_Edit.mp4')
