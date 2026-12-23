"""Testes unitários de fonética (PT-BR / EN) e Smith-Waterman."""

from __future__ import annotations

from music_identifier.domain.policies import LanguageCode
from music_identifier.lyric_search_engine.phonetic import (
    ENProfile,
    LanguageProfileRegistry,
    PTBRProfile,
    metaphone_en,
    metaphone_ptbr,
    smith_waterman_phonetic,
)


def test_metaphone_ptbr_and_en() -> None:
    assert metaphone_ptbr("coração") == "KRS"
    assert metaphone_ptbr("corassão") == "KRS"
    assert metaphone_ptbr("sentir") == "SNTR"
    assert metaphone_ptbr("trabalho")
    assert metaphone_en("night") == metaphone_en("knight")
    assert metaphone_en("phone") == "FN"


def test_language_profile_registry_detection() -> None:
    registry = LanguageProfileRegistry()
    pt_prof = registry.get(LanguageCode.AUTO, "eu nao quero mais viver sem voce")
    en_prof = registry.get(LanguageCode.AUTO, "i do not want to live without you in the night")
    assert isinstance(pt_prof, PTBRProfile)
    assert isinstance(en_prof, ENProfile)
    assert pt_prof.is_hallucination("Obrigado por assistir")
    assert pt_prof.is_hallucination("RRRRRRRRRRRRRRRR")
    assert not pt_prof.is_hallucination("Prefiro arriscar do que nunca sentir")


def test_smith_waterman_recovers_phonetic_near_matches() -> None:
    profile = PTBRProfile()

    # "coração centir" vs "o que o coração sentir" (troca ortográfica/fonética c/s)
    res1 = smith_waterman_phonetic(
        profile.normalize_tokens("coração centir"),
        profile.normalize_tokens("o que o coração sentir"),
        profile,
    )
    assert res1.matched_tokens == 2
    assert res1.normalized_score >= 0.70

    # "prefiro arriscar do que nunca senti" vs "...sentir"
    res2 = smith_waterman_phonetic(
        profile.normalize_tokens("prefiro arriscar do que nunca senti"),
        profile.normalize_tokens("prefiro arriscar do que nunca sentir"),
        profile,
    )
    assert res2.normalized_score >= 0.90

    # "não quero controlar" vs "nao quero controle"
    res3 = smith_waterman_phonetic(
        profile.normalize_tokens("não quero controlar"),
        profile.normalize_tokens("nao quero controle"),
        profile,
    )
    assert res3.matched_tokens == 3
    assert res3.normalized_score >= 0.80
