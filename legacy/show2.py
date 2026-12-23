"""Show2: mel stem puro -> whisper v3 + qwen segmentado."""
import ctypes, glob, json, os, shutil, sys, time
for so in glob.glob('/usr/local/lib/python*/dist-packages/nvidia/*/lib/lib*.so*'):
    try: ctypes.CDLL(so, mode=ctypes.RTLD_GLOBAL)
    except OSError: pass
sys.path.insert(0, '/content')
import transcribe_music as tm
from transcribe_music import extract_stereo, isolate_vocals, to_16k_mono_linear, rms_segments
WORK = tm.CFG.work
tm.CFG.sep_model = 'vocals_mel_band_roformer.ckpt'
t0 = time.time()
os.makedirs(WORK, exist_ok=True)
stereo = f'{WORK}/mix44_2.wav'
extract_stereo('/content/show2.flac', stereo)
vocal = isolate_vocals(stereo, False)
shutil.copy(vocal, f'{WORK}/stem2_mel.wav')
v16 = f'{WORK}/stem2_16k.wav'
to_16k_mono_linear(vocal, v16)
print('separacao', round(time.time()-t0), 's', flush=True)

from faster_whisper import WhisperModel
import soundfile as sf
model = WhisperModel('large-v3', device='cuda', compute_type='float16')
audio, sr = sf.read(v16, dtype='float32')
segs, info = model.transcribe(audio, language='pt', beam_size=5, condition_on_previous_text=False)
res = {'whisper': [{'start': round(s.start,1), 'end': round(s.end,1),
        'avg_logprob': round(s.avg_logprob,3), 'text': s.text.strip()} for s in segs]}
print('--- whisper v3 ---', flush=True)
for s in res['whisper']: print(s['start'], s['end'], s['avg_logprob'], s['text'], flush=True)
del model
import torch; torch.cuda.empty_cache()

from qwen_asr import Qwen3ASRModel
qwen = Qwen3ASRModel.from_pretrained('Qwen/Qwen3-ASR-1.7B', dtype=torch.bfloat16, device_map='cuda:0')
textos = []
for a, b in rms_segments(v16, 125.5):
    clip = f'{WORK}/clip.wav'; tm.slice_wav(v16, clip, a, b)
    r = qwen.transcribe(audio=clip, language='Portuguese')
    textos.append({'start': round(a,1), 'end': round(b,1), 'text': r[0].text})
    print(f'qwen [{a:.0f}-{b:.0f}]', r[0].text, flush=True)
res['qwen'] = textos
json.dump(res, open('/content/show2-resultado.json','w'), ensure_ascii=False)
print('tempo total', round(time.time()-t0), 's')
