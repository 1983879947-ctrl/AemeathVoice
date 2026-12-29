"""Normalize numeric output in the Mandarin benchmark. Does not change TTS text.

Examples in this suite contain counting, small quantities, dates and clock
times. The rules are applied to each string in isolation. In particular the
hypothesis is never expanded to whichever reading matches the target better.
"""
import re
import unicodedata

_DIGITS = "零一二三四五六七八九"
_TABLE = str.maketrans("0123456789", _DIGITS)
_UNITS = ("", "十", "百", "千")


def _cardinal(text):
    if len(text) > 4 or text.startswith("0"):
        return text.translate(_TABLE)
    result = []
    zero = False
    for i, char in enumerate(text):
        pos = len(text) - i - 1
        if char == "0":
            zero = True
            continue
        if zero:
            result.append("零")
            zero = False
        if not (i == 0 and pos == 1 and char == "1"):
            result.append(_DIGITS[int(char)])
        result.append(_UNITS[pos])
    return "".join(result)


def _sequence(text):
    # ASR often merges a spoken count into 123 or 1234. A run within a
    # longer count still matters when an endpoint was misrecognized.
    if len(text) < 3:
        return False
    return any(text[i:i + 3] in "0123456789" or text[i:i + 3] in "9876543210"
               for i in range(len(text) - 2))


def normalize_numbers(text):
    """Handle the benchmark cases, leaving punctuation to the phonetic scorer."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"(?<![0-9])([0-9]{1,2}):([0-5][0-9])(?![0-9])",
                  lambda m: _cardinal(str(int(m[1]))) + "点" + _cardinal(m[2]) + "分", text)

    def expand(match):
        s = match[0]
        unit = text[match.end():match.end() + 1]
        if (unit == "年" and len(s) == 4) or (unit not in ("分", "月", "日", "点") and _sequence(s)):
            return s.translate(_TABLE)
        return _cardinal(s)

    return re.sub(r"[0-9]+", expand, text)
