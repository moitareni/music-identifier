"""Matriz de isolamento: mel / bs / mel+decrowd / mel+decrowd+dereverb / bs+decrowd+dereverb
-> whisper large-v3 pt. Roda no Colab."""
import ctypes, glob, json, os, sys, time
for so in glob.glob('/usr/local/lib/python*/dist-packages/nvidia/*/lib/lib*.so*'):
    try: ctypes.CDLL(so, mode=ctypes.RTLD_GLOBAL)
    except OSError: pass
sys.path.insert(0, '/content')
import transcribe_music as tm
from transcribe_music import extract_stereo, isolate_vocals, to_16k_mono_linear, mean_db
WORK = tm.CFG.work
os.makedirs(WORK, exist_ok=True)
t0 = time.time()
stereo = f'{WORK}/mix44.wav'
if not os.path.exists(stereo): extract_stereo('/content/show.flac', stereo)

from faster_whisper import WhisperModel
import soundfile as sf
model = WhisperModel('large-v3', device='cuda', compute_type='float16')

def transcribe(path):
    audio, sr = sf.read(path, dtype='float32')
    segs, info = model.transcribe(audio, language='pt', beam_size=5,
        condition_on_previous_text=False)
    return [{'start': round(s.start,1), 'end': round(s.end,1),
             'avg_logprob': round(s.avg_logprob,3), 'text': s.text.strip()} for s in segs]

variantes = [
    ('mel', 'vocals_mel_band_roformer.ckpt', False),
    ('mel_live', 'vocals_mel_band_roformer.ckpt', True),
    ('bs', 'model_bs_roformer_ep_317_sdr_12.9755.ckpt', False),
    ('bs_live', 'model_bs_roformer_ep_317_sdr_12.9755.ckpt', True),
]
res = {}
for nome, sep_model, live in variantes:
    tm.CFG.sep_model = sep_model
    vocal = isolate_vocals(stereo, live)
    v16 = f'{WORK}/vocal_{nome}.wav'
    to_16k_mono_linear(vocal, v16)
    # guarda stem 44.1k p/ enhancement depois
    import shutil; shutil.copy(vocal, f'{WORK}/stem_{nome}.wav')
    res[nome] = transcribe(v16)
    print(f'--- {nome} (live={live}) mean_db={mean_db(vocal):.1f} t={time.time()-t0:.0f}s ---', flush=True)
    for s in res[nome]: print(s['start'], s['end'], s['avg_logprob'], s['text'], flush=True)
json.dump(res, open('/content/matriz-isolamento.json','w'), ensure_ascii=False)
print('tempo total', round(time.time()-t0), 's')
