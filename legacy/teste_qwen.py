"""Qwen3-ASR-1.7B sobre stems: mel, bs, mel+denoise. Segmentos RMS + inteiro."""
import json, sys, time
sys.path.insert(0, '/content')
import transcribe_music as tm
from transcribe_music import to_16k_mono_linear, rms_segments
WORK = tm.CFG.work
t0 = time.time()

import torch
from qwen_asr import Qwen3ASRModel
model = Qwen3ASRModel.from_pretrained('Qwen/Qwen3-ASR-1.7B',
    dtype=torch.bfloat16, device_map='cuda:0',
    forced_aligner='Qwen/Qwen3-ForcedAligner-0.6B',
    forced_aligner_kwargs=dict(dtype=torch.bfloat16, device_map='cuda:0'))
print('qwen carregado', round(time.time()-t0), 's', flush=True)

def transcribe(path):
    r = model.transcribe(audio=path, language='Portuguese', return_time_stamps=True)
    return r[0].text

res = {}
for nome, stem in [('mel', f'{WORK}/stem_mel.wav'), ('bs', f'{WORK}/stem_bs.wav'),
                   ('mel_denoise', f'{WORK}/denoise_mel_0.6.wav')]:
    v16 = f'{WORK}/qwen_{nome}_16k.wav'
    to_16k_mono_linear(stem, v16)
    segs = rms_segments(v16, 95.8)
    print(nome, 'segmentos', [(round(a), round(b)) for a, b in segs], flush=True)
    textos = []
    for a, b in segs:
        clip = f'{WORK}/clip.wav'
        tm.slice_wav(v16, clip, a, b)
        txt = transcribe(clip)
        textos.append({'start': round(a,1), 'end': round(b,1), 'text': txt})
        print(f'[{a:.0f}-{b:.0f}]', txt, flush=True)
    res[nome] = textos
    print(f'--- {nome} t={time.time()-t0:.0f}s ---', flush=True)
json.dump(res, open('/content/teste-qwen.json','w'), ensure_ascii=False)
print('tempo total', round(time.time()-t0), 's')
