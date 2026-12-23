"""Rankeia janelas de fragmentos de transcrição de show ao vivo.

Problema (apontado pelo Reni em 2026-12-21): a maior parte da transcrição
vem errada, então buscar a frase inteira falha. Antes de buscar, é preciso
estimar em qual janela curta (3 a 5 palavras) confiar.

Sinais usados, em ordem de força:
1. Concordância entre dois transcritores (quando houver): palavra igual nos
   dois modelos é o sinal mais forte. Hoje o Qwen crashou nos testes, então
   esse sinal ainda não existe nos dados salvos.
2. Probabilidade por palavra do Whisper (quando salva): média geométrica
   da janela. Nos testes v3 salvos só há avg_logprob por segmento, repetido
   igual em vários segmentos, então ele quase não discrimina.
3. Repetição em momentos distantes: indica um trecho real repetido da
   música (refrão), mas NÃO prova que as palavras estão certas. O modelo
   erra do mesmo jeito toda vez: "eu quero ir para o futebol" repetiu e
   estava errado. Por isso repetição tem peso baixo e teto.
4. Dois scores separados, porque eles brigam: confiança (a janela está
   certa?) e utilidade de busca (ela distingue a música?). Palavra rara
   ajuda a busca, mas em transcrição ruidosa palavra rara costuma ser
   fonema inventado ("coproló", "sedentor", "futebol"), então ela derruba
   a confiança e só sobe na utilidade. Janela certa e genérica ("eu não
   quero mais viver sem você") só identifica combinada com outra janela
   distante, por isso as consultas em pares.
5. Penalidades: alucinação clássica do Whisper ("obrigado", "amém"),
   palavra fora do vocabulário comum, janela sem verbo nem substantivo.

Uso:
  fragmentos_confiaveis.py transcricao-show2.md [--top 12]
  fragmentos_confiaveis.py frag.json

Saída: janelas rankeadas com os motivos e as consultas sugeridas para as
duas fontes combinadas com o Reni: Musixmatch (busca por trecho) e
google hacking `"trecho" site:letras.mus.br`.
"""
import argparse
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field

STOP = set(
    "eu voce ele ela nao que de do da em um uma o a os as e pra para com sem "
    "me te se ja vou vai quero mais muito quando onde como isso essa esse "
    "foi ser ter esta estao era sao ao aos na no nas nos pelo pela por".split()
)
HALLUCINATION = {"obrigado", "obrigada", "amem", "tchau", "inscreva", "legendas"}
# Palavras de conteúdo comuns em letra pt-BR: úteis, mas pouco distintivas.
COMMON_CONTENT = set(
    "amor coracao vida noite dia olhar olhos mao maos ceu mundo tempo "
    "sentir viver morrer voltar ficar querer saber dizer ver vir ir "
    "sofrer chorar gritar sonhar lembrar esquecer".split()
)


def norm_words(text):
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.findall(r"[a-z0-9]+", text)


@dataclass
class Segment:
    start: float
    end: float
    text: str
    avg_logprob: float | None = None
    word_probs: list[float] = field(default_factory=list)


@dataclass
class Window:
    words: tuple
    score: float          # prioridade de consulta: confiança x utilidade
    confidence: float     # chance de a janela estar certa
    utility: float        # poder de distinguir a música na busca
    reasons: list
    occurrences: int
    first_start: float

    @property
    def text(self):
        return " ".join(self.words)


def parse_markdown_table(path):
    segments = []
    for line in open(path, encoding="utf-8"):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 3:
            continue
        m = re.match(r"([\d.]+)[–-]([\d.]+)s", cells[0])
        if not m:
            continue
        try:
            conf = float(cells[1])
        except ValueError:
            conf = None
        segments.append(Segment(float(m.group(1)), float(m.group(2)), cells[2], conf))
    return segments


def parse_json(path):
    data = json.load(open(path, encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("segments") or data.get("whisper") or []
    segments = []
    for item in data:
        probs = [w["prob"] for w in item.get("words", []) if "prob" in w]
        segments.append(
            Segment(
                float(item.get("start", 0)),
                float(item.get("end", 0)),
                item.get("text", ""),
                item.get("avg_logprob"),
                probs,
            )
        )
    return segments


def load_segments(path):
    return parse_markdown_table(path) if path.endswith(".md") else parse_json(path)


def rank_windows(segments, sizes=(3, 4, 5)):
    occurrences = Counter()
    starts = defaultdict(list)
    confs = defaultdict(list)
    for seg in segments:
        words = norm_words(seg.text)
        seen_here = set()
        for size in sizes:
            for i in range(len(words) - size + 1):
                window = tuple(words[i : i + size])
                if window in seen_here:
                    continue
                seen_here.add(window)
                occurrences[window] += 1
                starts[window].append(seg.start)
                if seg.avg_logprob is not None:
                    confs[window].append(seg.avg_logprob)

    ranked = []
    for window, count in occurrences.items():
        content = [w for w in window if w not in STOP]
        if not content:
            continue
        confidence, utility, reasons = 0.0, 0.0, []

        # Confiança: palavra comum de conteúdo é o que o modelo acerta.
        # Palavra rara isolada é, em geral, fonema inventado.
        rare = [w for w in content if w not in COMMON_CONTENT and len(w) > 3]
        confidence += 0.5 * len(content) - 0.7 * len(rare)
        utility += 0.6 * len(content) + 0.9 * len(rare)
        if rare:
            reasons.append(f"palavra distintiva (ajuda busca, derruba confiança): {', '.join(sorted(set(rare)))}")
        if len(content) <= 1:
            utility -= 1.5
            reasons.append("quase só palavra genérica, só serve em par")

        # Repetição distante: prova trecho real repetido, não a palavra.
        spread = max(starts[window]) - min(starts[window]) if count > 1 else 0
        if count > 1 and spread >= 10:
            confidence += min(2.4, 0.8 * (count - 1))
            reasons.append(f"repete {count}x em {spread:.0f}s (trecho real, palavra não garantida)")
        elif count > 1:
            confidence += 0.2
            reasons.append(f"repete {count}x perto (pode ser eco do decoder)")

        # Confiança do segmento: fraca nos dados atuais, peso pequeno.
        if confs[window]:
            mean_conf = sum(confs[window]) / len(confs[window])
            confidence += max(-1.0, min(1.0, (mean_conf + 0.8) * 1.5))
            reasons.append(f"avg_logprob {mean_conf:.2f}")

        if any(w in HALLUCINATION for w in window):
            confidence -= 3.0
            reasons.append("alucinação clássica do Whisper")
        weird = [w for w in content if len(w) >= 8 and w not in COMMON_CONTENT]
        if weird and count == 1:
            confidence -= 0.8
            reasons.append(f"palavra estranha sem repetição: {', '.join(weird)}")

        score = confidence + 0.25 * utility
        ranked.append(Window(window, round(score, 2), round(confidence, 2), round(utility, 2), reasons, count, min(starts[window])))

    # Remove janelas contidas numa janela maior com score parecido.
    ranked.sort(key=lambda w: -w.score)
    kept = []
    for window in ranked:
        contained = any(
            len(set(window.words) & set(other.words)) >= min(len(window.words), len(other.words)) - 1
            and abs(window.first_start - other.first_start) < 15
            for other in kept
        )
        if not contained:
            kept.append(window)
    return kept


def query_plan(windows, budget=8):
    """Primeiro lote de consultas, pequeno e diverso de propósito.

    Consultar todas as janelas de uma vez queima a fonte: em 2026-12-21 os
    motores por trás do SearXNG local suspenderam por excesso de pedidos
    depois de uma rajada de testes. Então o plano sai em lotes: este lote
    alterna duas pistas, confiança (janela provavelmente certa) e utilidade
    (janela que distingue a música), porque elas brigam. No caso conhecido,
    a janela certa e distintiva ("prefiro arriscar do que nunca") ficou em
    17º no ranking geral, punida pelas palavras raras, mas é a 2ª da pista
    de utilidade e entra no primeiro lote. Janela genérica e certa entra
    pela pista de confiança. Quem decide é a busca, com votação por
    candidato e parada quando um candidato abre margem; só sem margem o
    próximo lote sai.
    """
    lanes = [
        ("confiança", sorted(windows, key=lambda w: -w.confidence)),
        ("utilidade", sorted(windows, key=lambda w: -w.utility)),
    ]
    plan, chosen = [], []
    while len(plan) < budget and any(lanes[i][1] for i in range(2)):
        for lane, queue in lanes:
            while queue:
                window = queue.pop(0)
                duplicate = any(
                    len(set(window.words) & set(other.words))
                    >= min(len(window.words), len(other.words)) - 1
                    and abs(window.first_start - other.first_start) < 15
                    for other in chosen
                )
                if duplicate:
                    continue
                chosen.append(window)
                plan.append((lane, window))
                break
            if len(plan) >= budget:
                break
    return plan


def suggested_queries(windows, budget=8):
    """Consultas do primeiro lote, mais pares de janelas distantes do lote:
    a música certa explica as duas, a errada não."""
    chosen = [window for _, window in query_plan(windows, budget)]
    queries = [f'"{window.text}" site:letras.mus.br' for window in chosen]
    for i, first in enumerate(chosen):
        for second in chosen[i + 1 :]:
            if abs(first.first_start - second.first_start) >= 15:
                queries.append(f'"{first.text}" "{second.text}" site:letras.mus.br')
                break
    return queries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arquivo")
    parser.add_argument("--top", type=int, default=12)
    args = parser.parse_args()

    segments = load_segments(args.arquivo)
    windows = rank_windows(segments)
    print(f"{len(segments)} segmentos, {len(windows)} janelas candidatas\n")
    for rank, window in enumerate(windows[: args.top], 1):
        print(f"{rank:2}. [prioridade {window.score:+.2f} | confiança {window.confidence:+.2f} | utilidade {window.utility:+.2f}] \"{window.text}\" "
              f"({window.occurrences}x, desde {window.first_start:.0f}s)")
        for reason in window.reasons:
            print(f"     - {reason}")
    print("\nPrimeiro lote de consultas (8, pistas alternadas; parar se um")
    print("candidato abrir margem, só então pensar no próximo lote):")
    for lane, window in query_plan(windows):
        print(f"  [{lane}] \"{window.text}\" site:letras.mus.br")
    print("\nPares distantes do lote (confirmação):")
    for query in suggested_queries(windows)[8:]:
        print(f"  {query}")


if __name__ == "__main__":
    main()
