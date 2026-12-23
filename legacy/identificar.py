"""Pipeline de identificação de música em gravação de show.

Etapas:
1. Separação vocal (Mel-Band RoFormer, stem puro — sem de-crowd/de-reverb,
   sem enhancement: testes de 2026-12-15 mostraram que pioram).
2. Transcrição Whisper large-v3 pt (fragmentos com confiança).
3. Busca de candidatos: discografia do artista no LRCLIB (se artista conhecido)
   ou busca aberta por fragmentos.
4. Scoring: overlap de n-gramas (2-4 palavras) entre fragmentos e letra,
   ponderado por raridade e repetição; top-5 com evidências.

Uso:
  identificar.py <audio> [--artista "Bullet Bane"]   # roda no Colab (etapas 1-2)
  identificar.py --fragmentos frag.json --artista "Bullet Bane"  # só scoring (local)
"""
import argparse, json, re, sys, unicodedata, urllib.parse, urllib.request
from collections import Counter

STOP = set("eu voce você ele ela nao não que de do da em um uma o a os as e é pra para com sem me te se ja já vou vai quero".split())

def norm(s):
    s = unicodedata.normalize('NFKD', s.lower())
    s = ''.join(c for c in s if not unicodedata.combining(c))
    return re.findall(r'[a-z0-9]+', s)

def ngrams(words, n):
    return [' '.join(words[i:i+n]) for i in range(len(words)-n+1)]

def fragment_ngrams(fragments):
    """n-gramas dos fragmentos, com peso: tamanho, repetição, palavras raras."""
    counter = Counter()
    for f in fragments:
        w = norm(f['text'])
        for n in (2, 3, 4):
            for g in ngrams(w, n):
                if all(x in STOP for x in g.split()):
                    continue
                counter[g] += n  # n-grama maior pesa mais
    return counter

def lrclib_search(query):
    url = 'https://lrclib.net/api/search?' + urllib.parse.urlencode({'q': query})
    req = urllib.request.Request(url, headers={'User-Agent': 'identificar-musica/1.0'})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)

def candidates_by_artist(artist):
    seen, out = set(), []
    for item in lrclib_search(artist):
        key = (item.get('artistName','').lower(), item.get('trackName','').lower())
        if key in seen or not item.get('plainLyrics'):
            continue
        if artist.lower() not in item.get('artistName','').lower():
            continue
        seen.add(key)
        out.append({'artist': item['artistName'], 'track': item['trackName'],
                    'album': item.get('albumName'), 'lyrics': item['plainLyrics']})
    return out

def score(frag_counter, lyrics):
    words = norm(lyrics)
    lyric_grams = set()
    for n in (2, 3, 4):
        lyric_grams.update(ngrams(words, n))
    hits = {g: w for g, w in frag_counter.items() if g in lyric_grams}
    return sum(hits.values()), sorted(hits, key=hits.get, reverse=True)

def candidates_expanded(artist, fragments):
    # LRCLIB devolve no maximo 20 por busca: expande com palavras
    # distintivas dos fragmentos para alcancar o resto da discografia.
    seen, out = set(), []
    queries = [artist]
    words = Counter()
    for f in fragments:
        for w in norm(f['text']):
            if w not in STOP and len(w) > 3:
                words[w] += 1
    queries += [f"{artist} {w}" for w, _ in words.most_common(12)]
    for q in queries:
        for item in lrclib_search(q):
            key = (item.get('artistName','').lower(), item.get('trackName','').lower())
            if key in seen or not item.get('plainLyrics'):
                continue
            if artist.lower() not in item.get('artistName','').lower():
                continue
            seen.add(key)
            out.append({'artist': item['artistName'], 'track': item['trackName'],
                        'album': item.get('albumName'), 'lyrics': item['plainLyrics']})
    return out

def identify(fragments, artist=None):
    fc = fragment_ngrams(fragments)
    cands = candidates_expanded(artist, fragments) if artist else []
    ranked = []
    for c in cands:
        s, hits = score(fc, c['lyrics'])
        if s > 0:
            ranked.append({**{k: c[k] for k in ('artist','track','album')},
                           'score': s, 'evidencias': hits[:8]})
    return sorted(ranked, key=lambda x: -x['score'])[:5]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fragmentos', help='JSON com lista de fragmentos {text}')
    ap.add_argument('--artista')
    args = ap.parse_args()
    fragments = json.load(open(args.fragmentos))
    if isinstance(fragments, dict):
        fragments = fragments.get('whisper') or fragments.get('segments') or []
    top = identify(fragments, args.artista)
    print(json.dumps(top, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
