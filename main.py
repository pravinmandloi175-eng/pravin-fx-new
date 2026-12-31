import os, uuid, json, math, random, shutil, subprocess, threading, time, re, tempfile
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
RENDER_LOCK = threading.Lock()  # Keep FFmpeg renders from competing for the 512 MiB instance.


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
    # Lightweight spectral-flux beat tracking. NumPy is enough; avoiding
    # librosa/numba keeps memory use lower on Render's small free instance.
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
    # A single concurrent FFmpeg render is safer on Render's 512 MiB free instance.
    with RENDER_LOCK:
        _render_job_impl(job_id, clip_paths, music_path, aspect, quality, intensity)


def _render_job_impl(job_id, clip_paths, music_path, aspect, quality, intensity):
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
        # Limit encoder parallelism and use a low-memory preset. This is important on
        # Render's 512 MiB free instance; ultrafast still produces H.264 MP4 output.
        preset='ultrafast'
        crf='22' if quality=='1080p' else '20'
        encoder_check = subprocess.run(
            [FFMPEG, '-hide_banner', '-encoders'],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        encoder_list = (encoder_check.stdout or '') + (encoder_check.stderr or '')
        if 'libx264' in encoder_list:
            video_codec_args = ['-c:v', 'libx264', '-preset', preset, '-crf', crf, '-threads', '1']
        else:
            # Compatibility fallback for bundled builds without the x264 encoder.
            video_codec_args = ['-c:v', 'mpeg4', '-q:v', '4', '-threads', '1']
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
            run(['ffmpeg','-y','-v','error','-filter_threads','1','-filter_complex_threads','1','-ss',f'{start:.3f}','-i',str(src),'-an','-vf',vf,'-t',f'{dur:.3f}',*video_codec_args,'-pix_fmt','yuv420p',str(seg)])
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
        h264 = 'libx264' in encoder_text
        codec_args = (
            ['-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '32']
            if h264 else ['-c:v', 'mpeg4', '-q:v', '5']
        )

        # A tiny end-to-end MP4 smoke test verifies video encoding, AAC audio,
        # muxing, and the same metadata probe used by real uploads.
        with tempfile.TemporaryDirectory(prefix='pravinfxx-health-') as temp_dir:
            test_file = Path(temp_dir) / 'render-health-test.mp4'
            run([
                'ffmpeg', '-y', '-v', 'error',
                '-f', 'lavfi', '-i', 'color=c=black:s=160x284:r=24:d=0.75',
                '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=44100:duration=0.75',
                '-shortest', *codec_args, '-pix_fmt', 'yuv420p',
                '-c:a', 'aac', '-b:a', '64k', '-movflags', '+faststart',
                str(test_file)
            ])
            test_duration, test_video = probe(test_file)
            test_bytes = test_file.stat().st_size
            if test_duration < 0.5 or not test_video or test_bytes < 1000:
                raise RuntimeError('FFmpeg smoke test produced an invalid MP4.')

        return {
            'ok': True,
            'ffmpeg': True,
            'ffmpeg_version': version_line,
            'h264_encoder': h264,
            'mp4_render_test': True,
            'git_commit': os.getenv('RENDER_GIT_COMMIT', 'unknown'),
            'test_duration_seconds': round(test_duration, 2),
            'test_file_bytes': test_bytes
        }
    except Exception as exc:
        return {'ok': False, 'ffmpeg': False, 'mp4_render_test': False, 'error': str(exc)[:700]}

MAX_TOTAL_UPLOAD_BYTES = 400 * 1024 * 1024


async def save_upload(upload: UploadFile, destination: Path, remaining_bytes: int) -> int:
    written = 0
    with destination.open('wb') as target:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            written += len(chunk)
            if written > remaining_bytes:
                target.close()
                destination.unlink(missing_ok=True)
                raise HTTPException(
                    413,
                    f'Total upload limit is {MAX_TOTAL_UPLOAD_BYTES // (1024 * 1024)} MB. '
                    'Please use shorter/compressed clips.'
                )
            target.write(chunk)
    await upload.close()
    return written


@app.post('/api/create')
async def create_job(background_tasks: BackgroundTasks, clips: List[UploadFile]=File(...), music: UploadFile=File(...), aspect: str=Form('9:16'), quality: str=Form('1080p'), intensity: str=Form('medium')):
    if not clips:
        raise HTTPException(400, 'Upload at least one video clip.')
    if aspect not in ['9:16', '16:9', '1:1']:
        raise HTTPException(400, 'Unsupported aspect ratio.')
    if quality not in ['1080p', '4k']:
        raise HTTPException(400, 'Unsupported export quality.')
    if intensity not in ['high', 'medium', 'low']:
        raise HTTPException(400, 'Unsupported cut frequency.')

    allowed_video = ['.mp4', '.mov', '.m4v', '.mkv', '.webm', '.avi']
    allowed_audio = ['.mp3', '.wav', '.m4a', '.aac', '.ogg', '.flac']
    for upload in clips:
        ext = Path(upload.filename or 'clip.mp4').suffix.lower()
        if ext not in allowed_video:
            raise HTTPException(400, f'Unsupported video format: {ext or "unknown"}')
    mext = Path(music.filename or 'music.mp3').suffix.lower()
    if mext not in allowed_audio:
        raise HTTPException(400, f'Unsupported audio format: {mext or "unknown"}')

    job_id = uuid.uuid4().hex[:12]
    work = DATA / job_id
    work.mkdir()
    clip_paths = []
    total_bytes = 0
    try:
        for i, upload in enumerate(clips):
            ext = Path(upload.filename or 'clip.mp4').suffix.lower() or '.mp4'
            path = work / f'clip_{i:03d}{ext}'
            size = await save_upload(upload, path, MAX_TOTAL_UPLOAD_BYTES - total_bytes)
            total_bytes += size
            clip_paths.append(path)

        music_path = work / f'music{mext}'
        total_bytes += await save_upload(music, music_path, MAX_TOTAL_UPLOAD_BYTES - total_bytes)
    except Exception:
        shutil.rmtree(work, ignore_errors=True)
        raise

    JOBS[job_id] = {
        'status': 'queued',
        'progress': 0,
        'message': f'Queued {len(clip_paths)} video clip(s) for beat editing',
        'upload_bytes': total_bytes
    }
    background_tasks.add_task(render_job, job_id, clip_paths, music_path, aspect, quality, intensity)
    return {'job_id': job_id, 'clips_received': len(clip_paths), 'upload_bytes': total_bytes}

@app.get('/api/status/{job_id}')
def status(job_id:str):
    if job_id not in JOBS: raise HTTPException(404,'Job not found')
    return JOBS[job_id]

@app.get('/api/download/{job_id}')
def download(job_id:str):
    p=DATA/job_id/'pravinfxx_beat_edit.mp4'
    if job_id not in JOBS or not p.exists(): raise HTTPException(404,'Export is not ready')
    return FileResponse(p,media_type='video/mp4',filename='PRAVIN_FX_Beat_Sync_Edit.mp4')
