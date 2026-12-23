"""Identificacao por google hacking via SearXNG local.
Janelas curtas dos fragmentos -> consultas "trecho" site:letras.mus.br
-> votacao por candidato (URL da musica), peso = posicao no resultado.
Musixmatch aposentado a pedido do Reni em 2026-12-21 (API recusando).
"""
import re, sys, time, unicodedata
from collections import Counter, defaultdict
import requests

SEARXNG="http://127.0.0.1:8888/search"
STOP=set("eu voce ele ela nao que de do da em um uma o a os as e pra para com sem me te se ja vou vai mais muito quando onde como isso essa esse foi ser ter".split())

def norm(t):
    t=unicodedata.normalize("NFKD",t.lower()); t="".join(c for c in t if not unicodedata.combining(c))
    return re.findall(r"[a-z0-9]+",t)

def janelas(segmentos, tamanhos=(5,4,3)):
    """segmentos: lista de textos. Gera janelas unicas, prioriza repetidas e com palavra de conteudo."""
    cont=Counter(); textos={}
    for seg in segmentos:
        w=norm(seg)
        for n in tamanhos:
            for i in range(len(w)-n+1):
                jan=tuple(w[i:i+n]); cont[jan]+=1; textos[jan]=" ".join(jan)
    def score(jan):
        conteudo=sum(1 for x in jan if x not in STOP)
        return (len(jan)*3 + conteudo*2 + min(cont[jan],3))
    return sorted(textos.values(), key=lambda t:-score(tuple(t.split())))

def buscar(trecho):
    q=f'"{trecho}" site:letras.mus.br'
    r=requests.get(SEARXNG,params={"q":q,"format":"json"},timeout=30); r.raise_for_status()
    out=[]
    for x in r.json().get("results",[]):
        url=x.get("url","")
        # so pagina de musica: letras.mus.br/<artista>/<musica>/ sem /traducao /significado etc
        m=re.match(r"https://www\.letras\.mus\.br/([^/]+)/([^/]+)/?$",url)
        if m: out.append({"titulo":x.get("title"),"url":url,"artista":m.group(1),"musica":m.group(2)})
    return out[:5]

def identificar(segmentos, max_consultas=18):
    votos=Counter(); evidencias=defaultdict(list); consultas=[]
    vistos=set()
    for trecho in janelas(segmentos):
        if trecho in vistos or len(consultas)>=max_consultas: continue
        vistos.add(trecho)
        # janela generica demais (so stopwords) nao consulta
        if sum(1 for x in trecho.split() if x not in STOP)<2: continue
        t=time.time(); res=buscar(trecho); consultas.append((trecho,len(res),round(time.time()-t,1)))
        for pos,c in enumerate(res):
            peso=3-pos if pos<3 else 0.5
            votos[c["url"]]+=peso; evidencias[c["url"]].append((trecho,c["titulo"]))
        time.sleep(0.4)
    ranking=sorted(votos.items(),key=lambda kv:-kv[1])
    return ranking, evidencias, consultas

if __name__=="__main__":
    import json, pathlib
    arq=pathlib.Path(sys.argv[1])
    if arq.suffix==".json":
        dados=json.loads(arq.read_text()); segmentos=[d["text"] for d in dados]
    else:
        segmentos=[l.split("|")[-2].strip() for l in arq.read_text().splitlines() if l.startswith("|") and "Fragmento" not in l and "---" not in l]
    t=time.time(); ranking,ev,cons=identificar(segmentos)
    print("consultas:")
    for c in cons: print(" ",c)
    print("ranking:")
    for url,v in ranking[:5]:
        print(f" {v:.1f} {url}")
        for trecho,titulo in ev[url]: print(f"    via \"{trecho}\" -> {titulo}")
    print("tempo total",round(time.time()-t,1),"s")
