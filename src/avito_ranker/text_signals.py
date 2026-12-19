"""Лексические признаки сходства запроса и заголовка.

Все значения считаются только по полям `query` и `title`: нормализация текста,
совпадение слов, чисел и «модельных» токенов. Внешние модели не используются.
"""

import re
import unicodedata
from functools import lru_cache
from typing import NamedTuple

KEY_COLUMNS = ["search_id", "item_id"]
TEXT_FEATURES = [
    "text_query_missing",
    "text_title_missing",
    "text_exact",
    "text_phrase",
    "text_word_coverage",
    "text_word_jaccard",
    "text_number_coverage",
    "text_number_conflict",
    "text_model_coverage",
    "text_model_conflict",
]

WORD_PATTERN = re.compile(r"[^\W_]+", flags=re.UNICODE)
NUMBER_PATTERN = re.compile(r"\d+")
REDACTED_PATTERN = re.compile(r"\[\s*скрыто\s*\]", flags=re.IGNORECASE)


class NormalizedText(NamedTuple):
    """Результат нормализации текста."""

    text: str
    words: frozenset[str]
    numbers: frozenset[str]
    model_tokens: frozenset[str]


@lru_cache(maxsize=32_768)
def normalize_text(text: str) -> NormalizedText:
    """Приводит текст к единому виду и разбивает его на токены.

    NFKC убирает различия в юникод-представлении, casefold — регистр,
    замена ё на е — частый вариант написания. Служебная пометка [скрыто]
    удаляется из текста, но её наличие отдельно проверяется в признаках.
    """
    normalized = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    words = WORD_PATTERN.findall(REDACTED_PATTERN.sub(" ", normalized))
    tokens = frozenset(words)
    numbers = frozenset(NUMBER_PATTERN.findall(normalized))
    # «Модельные» токены — слова с цифрами и буквами: артикулы вроде iphone13.
    model_tokens = frozenset(
        word
        for word in tokens
        if len(word) >= 3
        and NUMBER_PATTERN.search(word)
        and any(char.isalpha() for char in word)
    )
    return NormalizedText(" ".join(words), tokens, numbers, model_tokens)


def _coverage_and_conflict(
    query_tokens: frozenset[str], title_tokens: frozenset[str]
) -> tuple[float, bool]:
    """Доля токенов запроса в заголовке и флаг полного несовпадения."""
    if not query_tokens:
        return 0.0, False
    overlap = len(query_tokens & title_tokens)
    return overlap / len(query_tokens), bool(title_tokens and not overlap)


def lexical_signals(query: str, title: str) -> tuple[float | bool, ...]:
    """Возвращает 10 базовых лексических признаков в порядке TEXT_FEATURES."""
    query_info = normalize_text(query)
    title_info = normalize_text(title)
    overlap = len(query_info.words & title_info.words)
    number_coverage, number_conflict = _coverage_and_conflict(
        query_info.numbers, title_info.numbers
    )
    model_coverage, model_conflict = _coverage_and_conflict(
        query_info.model_tokens, title_info.model_tokens
    )
    return (
        not query_info.text,
        not title_info.text,
        bool(query_info.text and query_info.text == title_info.text),
        bool(
            query_info.text
            and f" {query_info.text} " in f" {title_info.text} "
        ),
        overlap / max(1, len(query_info.words)),
        overlap / max(1, len(query_info.words | title_info.words)),
        number_coverage,
        number_conflict,
        model_coverage,
        model_conflict,
    )
