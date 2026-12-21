import re

_MALAYALAM = re.compile(r"[ഀ-ൿ]")
_LINK = re.compile(r"https?://\S+|www\.\S+|\S+@\S+\.\w+")
# Not U+200D (zero-width joiner): Malayalam text uses it inside words.
_EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿⬀-⯿️]+")
_MARKDOWN = re.compile(r"[*_#`~>|]+")
_SPACES = re.compile(r"[ \t]+")


def is_malayalam(text: str) -> bool:
    """True when the text contains Malayalam script."""
    return bool(_MALAYALAM.search(text))


def has_link(text: str) -> bool:
    """True for web links and email addresses, which are better read than heard."""
    return bool(_LINK.search(text))


def speakable_text(text: str) -> str:
    """Removes what sounds bad when read aloud: links, emoji and formatting symbols."""
    text = _LINK.sub("", text)
    text = _EMOJI.sub("", text)
    text = _MARKDOWN.sub(" ", text)
    return "\n".join(_SPACES.sub(" ", line).strip() for line in text.splitlines() if line.strip())


def choose_language(detected: str, allowed: list[str]) -> str:
    """
    Picks the transcription language.
    Whisper often mistakes Malayalam for Tamil or another Indian language, so anything
    outside `allowed` falls back to the first allowed language.
    """
    return detected if detected in allowed else allowed[0]
