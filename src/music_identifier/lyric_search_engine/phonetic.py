"""Perfis linguísticos (PT-BR, EN), Metaphone puro e alinhamento Smith-Waterman fonético."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

from rapidfuzz import fuzz

from music_identifier.domain.policies import LanguageCode
from music_identifier.domain.ports import LanguageProfile

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_CHAR_RUN_RE = re.compile(r"([a-z])\1{4,}")

_PT_STOPWORDS = frozenset(
    [
        "eu", "voce", "ele", "ela", "nos", "eles", "elas", "nao", "que", "de", "do", "da",
        "dos", "das", "em", "um", "uma", "uns", "umas", "o", "a", "os", "as", "e", "pra",
        "para", "com", "sem", "me", "te", "se", "ja", "vou", "vai", "quero", "mais", "muito",
        "quando", "onde", "como", "isso", "essa", "esse", "foi", "ser", "ter", "esta", "estao",
        "era", "sao", "ao", "aos", "na", "no", "nas", "nos", "pelo", "pela", "por", "seu",
        "sua", "meu", "minha", "num", "numa", "to", "ta", "so", "mas", "ate", "ou", "nem", "pro",
    ]
)

_PT_COMMON_CONTENT = frozenset(
    [
        "amor", "coracao", "vida", "noite", "dia", "olhar", "olhos", "mao", "maos", "ceu",
        "mundo", "tempo", "sentir", "viver", "morrer", "voltar", "ficar", "querer", "saber",
        "dizer", "ver", "vir", "ir", "sofrer", "chorar", "gritar", "sonhar", "lembrar",
        "esquecer", "paz", "caminho", "lugar", "casa", "bem", "mal", "tudo", "nada", "gente",
        "agora", "hoje", "sempre", "nunca", "deixar", "fazer", "poder", "aqui", "la",
    ]
)

_PT_HALLUCINATION_PHRASES = (
    "obrigado por assistir",
    "obrigada por assistir",
    "inscreva se",
    "legendas pela comunidade",
    "o que e isso",
    "acropole e um movimento filosofico",
    "movimento filosofico internacional",
    "parabens goncalo",
    "jesus flores",
)

_PT_HALLUCINATION_WORDS = frozenset(
    ("obrigado", "obrigada", "amem", "tchau", "inscreva", "legendas", "musica")
)

_EN_STOPWORDS = frozenset(
    [
        "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us", "them",
        "my", "your", "his", "its", "our", "their", "the", "a", "an", "and", "or", "but",
        "if", "of", "in", "on", "at", "to", "for", "with", "without", "from", "by", "as",
        "is", "are", "was", "were", "be", "been", "being", "do", "does", "did", "have",
        "has", "had", "will", "would", "shall", "should", "can", "could", "may", "might",
        "must", "not", "no", "so", "that", "this", "these", "those", "what", "when",
        "where", "who", "why", "how", "all", "any", "some", "more", "just", "now", "then",
    ]
)

_EN_COMMON_CONTENT = frozenset(
    [
        "love", "heart", "life", "night", "day", "eyes", "hand", "hands", "sky", "world",
        "time", "feel", "live", "die", "back", "stay", "want", "know", "say", "see", "come",
        "go", "hurt", "cry", "scream", "dream", "remember", "forget", "peace", "way", "home",
        "good", "bad", "everything", "nothing", "people", "today", "always", "never", "leave",
        "make", "let", "here", "there",
    ]
)

_EN_HALLUCINATION_PHRASES = (
    "thanks for watching",
    "thank you for watching",
    "merry christmas",
    "happy new year",
    "subscribe to my channel",
    "subtitles by",
)

_EN_HALLUCINATION_WORDS = frozenset(("subscribe", "subtitles", "bye", "amen"))


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize_tokens(text: str) -> list[str]:
    """Normaliza texto para lista de tokens ASCII minúsculos."""
    return _TOKEN_RE.findall(_strip_accents(text))


def _dedupe_consecutive(text: str) -> str:
    if not text:
        return ""
    out = [text[0]]
    for ch in text[1:]:
        if ch != out[-1]:
            out.append(ch)
    return "".join(out)


def metaphone_ptbr(word: str) -> str:
    """Codificação Metaphone adaptada para Português Brasileiro (Python puro)."""
    # Preserva o som sibilante do 'ç' antes da remoção de acentos/diacríticos
    pre_cleaned = word.lower().replace("ç", "s")
    cleaned = "".join(ch for ch in _strip_accents(pre_cleaned) if ch.isalnum())
    if not cleaned:
        return ""
    if cleaned.isdigit():
        return cleaned

    n = len(cleaned)
    out: list[str] = []
    i = 0

    while i < n:
        ch = cleaned[i]
        prev_ch = cleaned[i - 1] if i > 0 else ""
        next_ch = cleaned[i + 1] if i + 1 < n else ""

        if i == 0 and ch in "aeiou":
            out.append(ch.upper())
            i += 1
            continue

        if ch == "h":
            i += 1
            continue

        if ch == "l":
            if next_ch == "h":
                out.append("1")
                i += 2
            elif i == n - 1 or next_ch not in "aeiou":
                out.append("U")
                i += 1
            else:
                out.append("L")
                i += 1
            continue

        if ch == "n":
            if next_ch == "h":
                out.append("3")
                i += 2
            elif i == n - 1:
                out.append("M")
                i += 1
            else:
                out.append("N")
                i += 1
            continue

        if ch == "m":
            out.append("M")
            i += 1
            continue

        if ch == "c":
            if next_ch == "h":
                out.append("X")
                i += 2
            elif next_ch in "ei":
                out.append("S")
                i += 1
            else:
                out.append("K")
                i += 1
            continue

        if ch == "p":
            if next_ch == "h":
                out.append("F")
                i += 2
            else:
                out.append("P")
                i += 1
            continue

        if ch == "s":
            if next_ch == "h":
                out.append("X")
                i += 2
            elif (next_ch == "c" and i + 2 < n and cleaned[i + 2] in "ei") or next_ch == "s":
                out.append("S")
                i += 2
            else:
                out.append("S")
                i += 1
            continue

        if ch == "q":
            out.append("K")
            if next_ch == "u" and i + 2 < n and cleaned[i + 2] in "ei":
                i += 2
            else:
                i += 1
            continue

        if ch == "g":
            if next_ch == "u" and i + 2 < n and cleaned[i + 2] in "ei":
                out.append("G")
                i += 2
            elif next_ch in "ei":
                out.append("J")
                i += 1
            else:
                out.append("G")
                i += 1
            continue

        if ch == "r":
            if next_ch == "r":
                out.append("R")
                i += 2
            else:
                out.append("R")
                i += 1
            continue

        if ch == "z":
            out.append("S")
        elif ch == "j":
            out.append("J")
        elif ch == "w":
            out.append("V")
        elif ch == "y":
            out.append("I")
        elif ch == "k":
            out.append("K")
        elif ch == "x":
            if prev_ch in "ei" and next_ch in "aeiou":
                out.append("X")
            else:
                out.append("S")
        elif ch in "bdfptv":
            out.append(ch.upper())
        # vogais internas são omitidas para tolerar trocas vocálicas do canto

        i += 1

    return _dedupe_consecutive("".join(out))


def metaphone_en(word: str) -> str:
    """Codificação Metaphone simplificada para Inglês (Python puro)."""
    cleaned = "".join(ch for ch in _strip_accents(word) if ch.isalnum())
    if not cleaned:
        return ""
    if cleaned.isdigit():
        return cleaned

    if cleaned[:2] in {"kn", "gn", "pn", "wr", "ae"}:
        cleaned = cleaned[1:]

    n = len(cleaned)
    out: list[str] = []
    i = 0

    while i < n:
        ch = cleaned[i]
        next_ch = cleaned[i + 1] if i + 1 < n else ""

        if i == 0 and ch in "aeiou":
            out.append(ch.upper())
            i += 1
            continue

        if ch == "p" and next_ch == "h":
            out.append("F")
            i += 2
            continue
        if ch == "c" and next_ch == "k":
            out.append("K")
            i += 2
            continue
        if ch in {"s", "c", "t"} and next_ch == "h":
            out.append("X")
            i += 2
            continue
        if ch == "c":
            out.append("S" if next_ch in "eiy" else "K")
            i += 1
            continue
        if ch == "g":
            if next_ch == "h" and i + 2 < n and cleaned[i + 2] not in "aeiou":
                i += 2
                continue
            out.append("J" if next_ch in "eiy" else "G")
            i += 1
            continue
        if ch == "q":
            out.append("KW" if next_ch == "u" else "K")
            i += 2 if next_ch == "u" else 1
            continue
        if ch == "x":
            out.append("KS")
            i += 1
            continue
        if ch == "z":
            out.append("S")
            i += 1
            continue
        if ch == "w" and next_ch not in "aeiou":
            i += 1
            continue
        if ch == "h":
            i += 1
            continue
        if ch in "bcdfjklmnprstv":
            out.append(ch.upper())

        i += 1

    return _dedupe_consecutive("".join(out))


class PTBRProfile:
    """Perfil linguístico para Português Brasileiro."""

    code: LanguageCode = LanguageCode.PT

    def normalize_tokens(self, text: str) -> list[str]:
        return normalize_tokens(text)

    def phonetic_encode(self, token: str) -> str:
        return metaphone_ptbr(token)

    def is_stopword(self, token: str) -> bool:
        return token in _PT_STOPWORDS

    def is_hallucination(self, text: str) -> bool:
        clean = " ".join(self.normalize_tokens(text))
        if not clean:
            return True
        if _CHAR_RUN_RE.search(clean):
            return True
        if any(phrase in clean for phrase in _PT_HALLUCINATION_PHRASES):
            return True
        tokens = clean.split()
        return all(tok in _PT_HALLUCINATION_WORDS for tok in tokens)

    def distinctiveness_weight(self, token: str) -> float:
        tok = _strip_accents(token).strip()
        if not tok or tok in _PT_HALLUCINATION_WORDS or _CHAR_RUN_RE.search(tok):
            return 0.0
        if tok in _PT_STOPWORDS or len(tok) <= 2:
            return 0.05
        if tok in _PT_COMMON_CONTENT:
            return 0.40
        if len(tok) >= 6:
            return 0.95
        return 0.72


class ENProfile:
    """Perfil linguístico para Inglês."""

    code: LanguageCode = LanguageCode.EN

    def normalize_tokens(self, text: str) -> list[str]:
        return normalize_tokens(text)

    def phonetic_encode(self, token: str) -> str:
        return metaphone_en(token)

    def is_stopword(self, token: str) -> bool:
        return token in _EN_STOPWORDS

    def is_hallucination(self, text: str) -> bool:
        clean = " ".join(self.normalize_tokens(text))
        if not clean:
            return True
        if _CHAR_RUN_RE.search(clean):
            return True
        if any(phrase in clean for phrase in _EN_HALLUCINATION_PHRASES):
            return True
        tokens = clean.split()
        return all(tok in _EN_HALLUCINATION_WORDS for tok in tokens)

    def distinctiveness_weight(self, token: str) -> float:
        tok = _strip_accents(token).strip()
        if not tok or tok in _EN_HALLUCINATION_WORDS or _CHAR_RUN_RE.search(tok):
            return 0.0
        if tok in _EN_STOPWORDS or len(tok) <= 2:
            return 0.05
        if tok in _EN_COMMON_CONTENT:
            return 0.40
        if len(tok) >= 6:
            return 0.95
        return 0.72


class LanguageProfileRegistry:
    """Registry de perfis linguísticos (prioridade PT-BR e EN)."""

    def __init__(self) -> None:
        self._profiles: dict[LanguageCode, LanguageProfile] = {
            LanguageCode.PT: PTBRProfile(),
            LanguageCode.EN: ENProfile(),
        }

    def register(self, profile: LanguageProfile) -> None:
        self._profiles[profile.code] = profile

    def detect(self, text: str) -> LanguageCode:
        tokens = normalize_tokens(text)
        if not tokens:
            return LanguageCode.PT
        pt_hits = sum(1 for tok in tokens if tok in _PT_STOPWORDS)
        en_hits = sum(1 for tok in tokens if tok in _EN_STOPWORDS)
        if en_hits > pt_hits:
            return LanguageCode.EN
        return LanguageCode.PT

    def get(self, code: LanguageCode, sample_text: str = "") -> LanguageProfile:
        if code == LanguageCode.AUTO:
            code = self.detect(sample_text)
        return self._profiles.get(code, self._profiles[LanguageCode.PT])


@dataclass(frozen=True)
class LocalAlignmentResult:
    """Resultado do alinhamento local Smith-Waterman fonético."""

    score: float
    normalized_score: float
    lyric_start_idx: int
    lyric_end_idx: int
    matched_tokens: int
    exact_matches: int
    phonetic_matches: int


def _pair_score(
    heard_tok: str,
    lyric_tok: str,
    heard_phon: str,
    lyric_phon: str,
) -> tuple[float, bool, bool]:
    if heard_tok == lyric_tok:
        return 2.2, True, False
    if heard_phon and heard_phon == lyric_phon:
        return 1.9, False, True
    if heard_phon and lyric_phon:
        sim = fuzz.ratio(heard_phon, lyric_phon) / 100.0
        if sim >= 0.72:
            return (2.0 * sim - 0.3), False, True
    return -1.2, False, False


def smith_waterman_phonetic(
    heard_tokens: Sequence[str],
    lyric_tokens: Sequence[str],
    profile: LanguageProfile,
    gap_penalty: float = 1.0,
) -> LocalAlignmentResult:
    """Alinhamento local Smith-Waterman combinando match lexical e fonético."""
    m = len(heard_tokens)
    n = len(lyric_tokens)
    if m == 0 or n == 0:
        return LocalAlignmentResult(0.0, 0.0, 0, 0, 0, 0, 0)

    heard_phon = [profile.phonetic_encode(tok) for tok in heard_tokens]
    lyric_phon = [profile.phonetic_encode(tok) for tok in lyric_tokens]

    dp = [[0.0] * (n + 1) for _ in range(m + 1)]
    trace = [[0] * (n + 1) for _ in range(m + 1)]  # 0=stop, 1=diag, 2=up, 3=left

    best_score = 0.0
    best_i = 0
    best_j = 0

    for i in range(1, m + 1):
        h_tok = heard_tokens[i - 1]
        h_ph = heard_phon[i - 1]
        row_dp = dp[i]
        prev_dp = dp[i - 1]
        row_tr = trace[i]
        for j in range(1, n + 1):
            sub, _, _ = _pair_score(h_tok, lyric_tokens[j - 1], h_ph, lyric_phon[j - 1])
            diag = prev_dp[j - 1] + sub
            up = prev_dp[j] - gap_penalty
            left = row_dp[j - 1] - gap_penalty

            val = 0.0
            direction = 0
            if diag > val and diag >= up and diag >= left:
                val = diag
                direction = 1
            elif up > val and up >= left:
                val = up
                direction = 2
            elif left > val:
                val = left
                direction = 3

            row_dp[j] = val
            row_tr[j] = direction
            if val > best_score:
                best_score = val
                best_i = i
                best_j = j

    if best_score <= 0.0:
        return LocalAlignmentResult(0.0, 0.0, 0, 0, 0, 0, 0)

    i, j = best_i, best_j
    start_j = j
    matched_tokens = 0
    exact_matches = 0
    phonetic_matches = 0
    single_matched_len = 0

    while i > 0 and j > 0 and trace[i][j] != 0:
        direction = trace[i][j]
        if direction == 1:
            sub, is_exact, is_phon = _pair_score(
                heard_tokens[i - 1],
                lyric_tokens[j - 1],
                heard_phon[i - 1],
                lyric_phon[j - 1],
            )
            if sub > 0.0:
                matched_tokens += 1
                single_matched_len = max(single_matched_len, len(heard_tokens[i - 1]))
                if is_exact:
                    exact_matches += 1
                elif is_phon:
                    phonetic_matches += 1
            start_j = j - 1
            i -= 1
            j -= 1
        elif direction == 2:
            i -= 1
        else:
            j -= 1

    # Evita falsos positivos de um único token curto
    if matched_tokens < 2 and single_matched_len < 7:
        return LocalAlignmentResult(0.0, 0.0, 0, 0, 0, 0, 0)

    max_possible = 2.2 * m
    normalized = min(1.0, max(0.0, best_score / max_possible))
    return LocalAlignmentResult(
        score=round(best_score, 4),
        normalized_score=round(normalized, 4),
        lyric_start_idx=start_j,
        lyric_end_idx=max(start_j, best_j - 1),
        matched_tokens=matched_tokens,
        exact_matches=exact_matches,
        phonetic_matches=phonetic_matches,
    )
