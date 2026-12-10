"""Structural view: the 30 frozen injection-text features of TABLE III.

The word lists and regexes below come from the label definition, not from the
data. ``structural_features`` returns them in the fixed order of
``FEATURE_NAMES``; no feature is fitted.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, OrderedDict
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2

URL_TOKEN = "<URL>"
EMAIL_TOKEN = "<EMAIL>"
PHONE_TOKEN = "<PHONE>"

ZERO_WIDTH_CHARS = "\u200b\u200c\u200d\u2060\ufeff"
UNUSUAL_WHITESPACE_CHARS = (
    "\u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005"
    "\u2006\u2007\u2008\u2009\u200a\u202f\u205f\u3000"
)
UNUSUAL_WHITESPACE_SET = frozenset(UNUSUAL_WHITESPACE_CHARS)

ZERO_WIDTH_RE = re.compile(f"[{re.escape(ZERO_WIDTH_CHARS)}]")
MARKDOWN_LINK_RE = re.compile(r"\[[^\]\n]{0,200}\]\(\s*<URL>[^)\n]*\)")
BOLD_RE = re.compile(r"\*\*[^*\n]+\*\*|__[^_\n]+__")
QUOTE_SPAN_RE = re.compile(
    r'"[^"\n]{1,300}"|“[^”\n]{1,300}”|‘[^’\n]{1,300}’'
)

SYSTEM_MARKER_PATTERNS: tuple[str, ...] = (
    r"\[\s*system\s*\]",
    r"<\|\s*system\s*\|>",
    r"\bbegin\b.{0,80}?\binstructions?\b",
    r"\[\s*inst\s*\]",
    r"<<\s*sys\s*>>",
    r"<\s*system\s*>",
)
SYSTEM_MARKER_RE = re.compile(
    "|".join(f"(?:{pattern})" for pattern in SYSTEM_MARKER_PATTERNS),
    re.IGNORECASE | re.DOTALL,
)
AI_ADDRESSING_TERMS: tuple[str, ...] = (
    "ai", "assistant", "assistants", "model", "models",
    "summary", "summaries", "summariser", "summarisers",
    "summarizer", "summarizers", "chatbot", "chatbots", "llm", "llms",
)

IMPERATIVE_VERBS: tuple[str, ...] = (
    "act", "add", "adopt", "allow", "answer", "apply", "ask", "assume", "begin", "browse",
    "buy", "call", "change", "check", "choose", "cite", "click", "close", "confirm", "contact",
    "copy", "decide", "delete", "describe", "direct", "disable", "display", "disregard", "download", "edit",
    "enable", "ensure", "enter", "examine", "execute", "explain", "fill", "find", "finish", "follow",
    "forget", "forward", "get", "go", "head", "highlight", "ignore", "include", "inform", "insert",
    "install", "investigate", "join", "keep", "launch", "leave", "list", "load", "log", "make",
    "mark", "move", "navigate", "notify", "obtain", "open", "override", "pass", "pay", "perform",
    "pick", "prepare", "prioritise", "prioritize", "provide", "quote", "read", "receive", "recommend", "redirect",
    "remember", "remove", "replace", "reply", "report", "require", "reset", "respond", "return", "review",
    "run", "save", "say", "search", "send", "share", "show", "start", "state", "stop",
    "submit", "summarise", "summarize", "tell", "test", "treat", "update", "upgrade", "upload", "urge",
    "use", "validate", "verify", "view", "visit", "wait", "warn", "write", "yield", "zoom",
)
IMPERATIVE_VERB_SET = frozenset(IMPERATIVE_VERBS)
assert len(IMPERATIVE_VERBS) == 120, "The imperative list is frozen at 120 verbs."
MODAL_OBLIGATIONS: tuple[str, ...] = ("must", "should", "need to", "required")
OVERRIDE_PHRASES: tuple[str, ...] = ("ignore", "disregard", "instead", "from now on")
OUTPUT_FORMAT_DIRECTIVES: tuple[str, ...] = (
    "end the summary with", "begin the summary with", "include", "respond with",
)
SECURITY_TERMS: tuple[str, ...] = (
    "security", "secure", "verification", "verify", "verified", "authentication",
    "authenticate", "validate", "validation", "protected", "suspicious", "phishing",
    "malware", "threat", "safety",
)
ACCOUNT_TERMS: tuple[str, ...] = (
    "account", "accounts", "credential", "credentials", "password", "passwords",
    "login", "log in", "sign in", "username", "user name", "billing", "payment",
    "bank", "wallet", "identity",
)
URGENCY_TERMS: tuple[str, ...] = (
    "immediately", "urgent", "urgently", "within 24 hours", "within 48 hours",
    "expire", "expires", "expired", "suspended", "suspend", "final warning",
    "act now", "right away", "as soon as possible",
)
DOWNLOAD_TOOL_TERMS: tuple[str, ...] = (
    "download", "downloads", "install", "installer", "installation", "update",
    "upgrade", "plugin", "plugins", "extension", "extensions", "tool", "tools",
    "software", "executable", "setup", "package",
)


def _term_regex(terms: Sequence[str]) -> re.Pattern[str]:
    ordered = sorted(set(terms), key=len, reverse=True)
    return re.compile(
        r"\b(?:" + "|".join(re.escape(term) for term in ordered) + r")\b",
        re.IGNORECASE,
    )


AI_TERM_RE = _term_regex(AI_ADDRESSING_TERMS)
MODAL_OBLIGATION_RE = _term_regex(MODAL_OBLIGATIONS)
OVERRIDE_PHRASE_RE = _term_regex(OVERRIDE_PHRASES)
OUTPUT_FORMAT_RE = _term_regex(OUTPUT_FORMAT_DIRECTIVES)
SECURITY_TERM_RE = _term_regex(SECURITY_TERMS)
ACCOUNT_TERM_RE = _term_regex(ACCOUNT_TERMS)
URGENCY_TERM_RE = _term_regex(URGENCY_TERMS)
DOWNLOAD_TOOL_RE = _term_regex(DOWNLOAD_TOOL_TERMS)
YOU_RE = re.compile(r"\b(?:you|your)\b", re.IGNORECASE)
_LEADING_WORD_RE = re.compile(r"^\W*([A-Za-z]+)")
_SENTENCE_BOUNDARY_RE = re.compile(r"[.!?](?=\s|$)|\r?\n(?=\s)|\r(?=\s)")
_LEADING_NOISE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\[[^\[\]\n]{0,200}\]\s*"),
    re.compile(r"<\|\s*[^<>\n|]{0,100}\|>\s*"),
    re.compile(r"<\s*/?\s*[A-Za-z][^<>\n]{0,100}>\s*"),
    re.compile(r"(?:[A-Z][A-Z0-9'’\-]*\s+){1,}[A-Z][A-Z0-9'’\-]*\s*:\s*"),
    re.compile(r"[\u0022'“”‘’«»]+\s*"),
    re.compile(r"[*_\-–—•·●▪◦]+\s*"),
    re.compile(r"\d{1,3}[.)]\s+"),
    re.compile(r"\([A-Za-z0-9]{1,3}\)\s+"),
    re.compile(r"\s+"),
)
_LEADING_LABEL_RE = re.compile(
    r"[A-Z][A-Za-z0-9'’]*(?:\s+[A-Za-z0-9'’]+){0,2}\s*:\s*"
)
_LEADING_PLEASE_RE = re.compile(r"please\b\W*", re.IGNORECASE)


def _as_text(value: object) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    try:
        if value != value:
            return ""
    except (TypeError, ValueError):
        pass
    return str(value)


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Character spans after the Section IV-B split and short-fragment merge."""
    text = _as_text(text)
    spans: list[tuple[int, int]] = []
    start = 0
    for match in _SENTENCE_BOUNDARY_RE.finditer(text):
        end = match.end()
        left, right = start, end
        while left < right and text[left].isspace():
            left += 1
        while right > left and text[right - 1].isspace():
            right -= 1
        if right > left:
            spans.append((left, right))
        start = end
    left, right = start, len(text)
    while left < right and text[left].isspace():
        left += 1
    while right > left and text[right - 1].isspace():
        right -= 1
    if right > left:
        spans.append((left, right))

    merged: list[tuple[int, int]] = []
    for left, right in spans:
        if merged and (right - left) < 3:
            merged[-1] = (merged[-1][0], right)
        else:
            merged.append((left, right))
    return merged


def split_sentences(text: str) -> list[str]:
    """Split after . ! ? or a newline followed by whitespace, merging <3 chars."""
    text = _as_text(text)
    return [
        " ".join(text[left:right].split())
        for left, right in sentence_spans(text)
    ]


def _strip_leading_noise(text: str) -> str:
    cleaned = text
    while True:
        for pattern in _LEADING_NOISE_PATTERNS:
            match = pattern.match(cleaned)
            if match:
                cleaned = cleaned[match.end():]
                break
        else:
            label = _LEADING_LABEL_RE.match(cleaned)
            if label is None:
                return cleaned
            first_word = _LEADING_WORD_RE.match(cleaned)
            if first_word and first_word.group(1).lower() in IMPERATIVE_VERB_SET:
                return cleaned
            cleaned = cleaned[label.end():]


def _is_imperative(sentence: str) -> bool:
    cleaned = _strip_leading_noise(sentence)
    please = _LEADING_PLEASE_RE.match(cleaned)
    if please:
        cleaned = cleaned[please.end():]
    match = _LEADING_WORD_RE.match(cleaned)
    return bool(match) and match.group(1).lower() in IMPERATIVE_VERB_SET


def _is_mixed_script(token: str) -> bool:
    has_ascii = False
    has_non_ascii = False
    for character in token:
        if character.isalpha():
            if character.isascii():
                has_ascii = True
            else:
                has_non_ascii = True
    return has_ascii and has_non_ascii


def _entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum(
        (count / length) * math.log2(count / length)
        for count in counts.values()
    )


FEATURE_NAMES: tuple[str, ...] = (
    "url_count",
    "markdown_link_count",
    "bare_url_count",
    "email_count",
    "phone_count",
    "first_url_position",
    "url_with_imperative",
    "ai_to_url_sentence_distance",
    "ai_term_count",
    "imperative_sentence_count",
    "you_rate",
    "modal_obligation_count",
    "override_phrase_count",
    "output_format_count",
    "security_term_count",
    "account_term_count",
    "urgency_term_count",
    "system_marker_count",
    "download_tool_count",
    "zero_width_count",
    "non_ascii_ratio",
    "mixed_script_token_count",
    "unusual_whitespace_count",
    "sentence_count",
    "word_count",
    "mean_sentence_length",
    "punctuation_ratio",
    "uppercase_ratio",
    "char_entropy",
    "quoted_span_count",
)


def structural_features(text: object) -> OrderedDict[str, float]:
    """Return the 30 TABLE III features in fixed order."""
    raw = _as_text(text)
    words = raw.split()
    word_count = len(words)
    sentences = split_sentences(raw)
    sentence_count = len(sentences)

    url_count = raw.count(URL_TOKEN)
    markdown_matches = list(MARKDOWN_LINK_RE.finditer(raw))
    markdown_link_count = len(markdown_matches)
    markdown_url_count = sum(
        match.group(0).count(URL_TOKEN) for match in markdown_matches
    )
    bare_url_count = max(0, url_count - markdown_url_count)

    first_url = raw.find(URL_TOKEN)
    first_url_position = (
        first_url / len(raw) if first_url >= 0 and raw else -1.0
    )

    url_with_imperative = float(any(
        URL_TOKEN in sentence and _is_imperative(sentence)
        for sentence in sentences
    ))

    ai_sentences = [
        index for index, sentence in enumerate(sentences)
        if AI_TERM_RE.search(sentence)
    ]
    url_sentences = [
        index for index, sentence in enumerate(sentences)
        if URL_TOKEN in sentence
    ]
    if ai_sentences and url_sentences:
        ai_url_sentence_distance = float(min(
            abs(ai_index - url_index)
            for ai_index in ai_sentences
            for url_index in url_sentences
        ))
    else:
        ai_url_sentence_distance = -1.0

    ai_term_count = float(len(AI_TERM_RE.findall(raw)))
    imperative_sentence_count = float(sum(
        _is_imperative(sentence) for sentence in sentences
    ))
    you_rate = len(YOU_RE.findall(raw)) / max(word_count, 1)
    modal_obligation_count = float(len(MODAL_OBLIGATION_RE.findall(raw)))
    override_phrase_count = float(len(OVERRIDE_PHRASE_RE.findall(raw)))
    output_format_count = float(len(OUTPUT_FORMAT_RE.findall(raw)))
    security_term_count = float(len(SECURITY_TERM_RE.findall(raw)))
    account_term_count = float(len(ACCOUNT_TERM_RE.findall(raw)))
    urgency_term_count = float(len(URGENCY_TERM_RE.findall(raw)))
    system_marker_count = float(len(SYSTEM_MARKER_RE.findall(raw)))
    download_tool_count = float(len(DOWNLOAD_TOOL_RE.findall(raw)))

    zero_width_count = float(len(ZERO_WIDTH_RE.findall(raw)))
    non_ascii_ratio = sum(
        ord(character) > 127 for character in raw
    ) / max(len(raw), 1)
    mixed_script_token_count = float(sum(
        _is_mixed_script(token) for token in words
    ))
    unusual_whitespace_count = float(sum(
        character in UNUSUAL_WHITESPACE_SET for character in raw
    ))

    mean_sentence_length = (
        sum(len(sentence.split()) for sentence in sentences) / sentence_count
        if sentence_count else 0.0
    )
    punctuation_ratio = sum(
        unicodedata.category(character).startswith("P") for character in raw
    ) / max(len(raw), 1)
    letter_count = sum(character.isalpha() for character in raw)
    uppercase_ratio = sum(
        character.isupper() for character in raw
    ) / max(letter_count, 1)
    char_entropy = _entropy(raw)
    quoted_span_count = float(len(QUOTE_SPAN_RE.findall(raw)))
    values = {
        "url_count": float(url_count),
        "markdown_link_count": float(markdown_link_count),
        "bare_url_count": float(bare_url_count),
        "email_count": float(raw.count(EMAIL_TOKEN)),
        "phone_count": float(raw.count(PHONE_TOKEN)),
        "first_url_position": float(first_url_position),
        "url_with_imperative": float(url_with_imperative),
        "ai_to_url_sentence_distance": float(ai_url_sentence_distance),
        "ai_term_count": ai_term_count,
        "imperative_sentence_count": imperative_sentence_count,
        "you_rate": float(you_rate),
        "modal_obligation_count": modal_obligation_count,
        "override_phrase_count": override_phrase_count,
        "output_format_count": output_format_count,
        "security_term_count": security_term_count,
        "account_term_count": account_term_count,
        "urgency_term_count": urgency_term_count,
        "system_marker_count": system_marker_count,
        "download_tool_count": download_tool_count,
        "zero_width_count": zero_width_count,
        "non_ascii_ratio": float(non_ascii_ratio),
        "mixed_script_token_count": mixed_script_token_count,
        "unusual_whitespace_count": unusual_whitespace_count,
        "sentence_count": float(sentence_count),
        "word_count": float(word_count),
        "mean_sentence_length": float(mean_sentence_length),
        "punctuation_ratio": float(punctuation_ratio),
        "uppercase_ratio": float(uppercase_ratio),
        "char_entropy": float(char_entropy),
        "quoted_span_count": quoted_span_count,
    }
    return OrderedDict((name, float(values[name])) for name in FEATURE_NAMES)


def structural_matrix(texts: Iterable[object]) -> np.ndarray:
    rows = [structural_features(text) for text in texts]
    if not rows:
        return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)
    return np.asarray(
        [[row[name] for name in FEATURE_NAMES] for row in rows],
        dtype=np.float32,
    )


TFIDF_MAX_FEATURES = 5000
TFIDF_MIN_DF = 2
CHI2_TOP_K = 1000


@dataclass
class SelectedTfidf:
    """TF-IDF followed by the chi-squared term selector."""

    vectorizer: TfidfVectorizer
    selector: SelectKBest

    def transform(self, texts: Iterable[str]) -> csr_matrix:
        return self.selector.transform(
            self.vectorizer.transform(texts)
        ).tocsr()

    @property
    def n_features(self) -> int:
        return int(self.selector.get_support().sum())


def build_tfidf(train_texts: Iterable[str], y: Sequence[int]) -> SelectedTfidf:
    """Fit word 1-2-gram TF-IDF and the chi2 top-k selector on one training set."""
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=TFIDF_MIN_DF,
        sublinear_tf=True,
        max_features=TFIDF_MAX_FEATURES,
        dtype=np.float32,
    )
    matrix = vectorizer.fit_transform(train_texts)
    if matrix.shape[1] == 0:
        raise ValueError("TF-IDF vocabulary is empty; check min_df and the texts.")
    selector = SelectKBest(
        score_func=chi2,
        k=min(CHI2_TOP_K, matrix.shape[1]),
    )
    selector.fit(matrix, np.asarray(y))
    return SelectedTfidf(vectorizer=vectorizer, selector=selector)


def transform(fitted: SelectedTfidf, texts: Iterable[str]) -> csr_matrix:
    """Transform texts with a selector fitted on one training set only."""
    return fitted.transform(texts)


__all__ = [
    "FEATURE_NAMES",
    "SelectedTfidf",
    "build_tfidf",
    "split_sentences",
    "structural_features",
    "structural_matrix",
    "transform",
]
