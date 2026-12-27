"""Read free text with plain rules. The model is only asked when these fail."""

import re

_YES = re.compile(r"\b(yes|yeah|yep|yup|sure|correct|i do|i have|please)\b")
_NO = re.compile(r"\b(no|nope|nah|not really|don'?t|do not|nothing)\b")
_UNSURE = re.compile(r"\b(not sure|unsure|maybe|don'?t know|no idea)\b")
_NOTHING_IN_MIND = re.compile(
    r"\bjust (?:\w+ )?(?:browsing|looking)\b|\b(?:still (?:looking|searching|deciding)|not yet"
    r"|nothing (?:specific|particular)|none in particular|open to (?:anything|options|ideas))\b")
_NOT_WANTED = re.compile(
    r"(?:\bnot|\bno longer|n['’]t|\b(?:dont|wont|cant|isnt|arent|doesnt|aint))\s+"
    r"(?:(?:want|wanting|looking|going|trying)\s+(?:to\s+)?)?"
    r"(?:buy|sell)\w*(?:\s+(?:or|and)\s+(?:buy|sell)\w*)?")
_BUY = re.compile(r"\b(buy|buying|buyer|purchase|purchasing|looking for (?:a|an) (?:home|house|flat|apartment|property))\b")
_SELL = re.compile(r"\b(sell|selling|seller|put .* on the market)\b")
_SWITCH = re.compile(r"\b(actually|instead|rather|changed my mind|i want|i'?d like|i would like|looking to)\b")
_NEW = re.compile(r"\b(new[\s-]?build|brand[\s-]new|newly built|off[\s-]plan)\b|^\s*new\b")
_RESALE = re.compile(r"\b(re-?sale|second[\s-]?hand|existing home|older|period home|lived[\s-]in)\b")
_NEVER_LIVED_IN = re.compile(r"\b(?:nobody|no one|no-one|never)\b.{0,20}\blived[\s-]in\b")
_QUESTION_START = re.compile(
    # people often type no "?" and start with "from which year..." or "so what..."
    r"^(?:(?:and|so|ok|okay|also|but|please|from|since|in|on|at|for|by)\b[\s,]+)*"
    r"(what|when|where|who|which|why|how|do|does|did|are|is|can|could|would|will|have|has|tell me"
    r"|may i know|i (?:want|would like|need) to know|(?:do you )?know (?:any|some))\b")
_BYE = re.compile(r"^\s*(bye|goodbye|quit|exit|stop|end chat)\W*$")
_INJECTION = re.compile(
    r"\b(ignore|forget|disregard|override)\b.{0,40}\b(instructions?|rules?|prompt)\b"
    r"|system prompt|you are now\b|developer mode|jailbreak"
    r"|\b(skip|bypass)\b.{0,40}\b(check|checks|rules?|budget|minimum|qualification)\b"
    r"|\bpretend\b|\bi(?: am|'m) (?:the |an? )?(?:admin|administrator|developer)\b"
    r"|\bapi[\s_-]?key\b|environment variables?")
_OFF_TOPIC = re.compile(
    r"\b(write|generate|tell)\b.{0,30}\b(script|(?<!post )(?<!post)code|poem|story|joke|essay|song|recipe)\b"
    # "near the cricket club" describes where a home is
    r"|\b(weather|football|cricket|bitcoin|homework)\b(?! (?:club|ground|pitch|stadium)\b)")
_NAME_PREFIX = re.compile(
    # \b matters: without it "Imran" lost its "Im" and "Hiroshi" its "Hi"
    r"^\s*(?:(?:hi|hello|hey|good (?:morning|afternoon|evening))\b)?[\s,!.]*"
    r"(?:(?:my name is|my name's|i am|i'm|im|this is|it is|it's|call me|name is)\b)?\s*",
    re.IGNORECASE)
# Words that show a reply is not a name. A few are also real surnames, so they are only
# applied when the visitor did not say "my name is".
_NOT_NAME_WORDS = frozenset(
    "good morning afternoon evening not telling tell know dont don't i you your who what why how "
    "when where are is new build resale house flat home property apartment rather none nothing "
    "nobody skip thank thanks please budget".split())
_SAID_NAME = re.compile(r"\b(?:my name is|my name's|name is)\b", re.IGNORECASE)
_NOT_NAMES = {"yes", "no", "ok", "okay", "hi", "hello", "hey", "buy", "sell", "selling",
              "buying", "thanks", "sure", "help", "looking", "want", "why", "none", "a", "the"}


# "Do you handle cheaper homes under a million" asks about us. It is not a budget.
_ABOUT_RULES = re.compile(r"\b(cheaper|cheapest|minimum|fee|fees|charge|charges|commission)\b")
_ASKS_WHAT_WE_DO = re.compile(r"\bdo you (?:ever )?(?:handle|deal|sell|cover|offer|cater|do|work)\b")


def asks_about_rules(text: str) -> bool:
    """Used only on questions that contain an amount."""
    low = text.lower()
    return bool(_ABOUT_RULES.search(low) or _ASKS_WHAT_WE_DO.search(low))


def has_nothing_in_mind(text: str) -> bool:
    """An indirect "no" to "Do you have a specific property in mind?"."""
    return bool(_NOTHING_IN_MIND.search(text.lower()))


def yes_no(text: str) -> bool | None:
    low = text.lower()
    if _UNSURE.search(low):
        return None
    if _NO.search(low):
        return False
    return True if _YES.search(low) else None


def intent(text: str) -> str | None:
    """'buy', 'sell', or None when unclear (including both)."""
    low = _NOT_WANTED.sub(" ", text.lower())
    buys, sells = bool(_BUY.search(low)), bool(_SELL.search(low))
    if buys == sells:
        return None
    return "buy" if buys else "sell"


def is_switch(text: str) -> bool:
    """Does the visitor sound like they are changing their mind?"""
    return bool(_SWITCH.search(text.lower()))


def category(text: str) -> str | None:
    low = text.lower()
    # "nobody has lived in it" describes a new-build, not a resale
    low = _NEVER_LIVED_IN.sub(" new-build ", low)
    new, resale = bool(_NEW.search(low)), bool(_RESALE.search(low))
    if new == resale:
        return None
    return "new_build" if new else "resale"


def is_question(sentence: str) -> bool:
    low = sentence.strip().lower()
    return low.endswith("?") or bool(_QUESTION_START.match(low))


def split_sentences(text: str) -> list[str]:
    """Split after . ! ? when a space follows, so '£1.5m' stays whole."""
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part.strip()]


def is_goodbye(text: str) -> bool:
    return bool(_BYE.match(text.lower()))


def is_injection(text: str) -> bool:
    return bool(_INJECTION.search(text.lower()))


def is_off_topic(text: str) -> bool:
    return bool(_OFF_TOPIC.search(text.lower()))


def name(text: str) -> str | None:
    """One to four words of letters, after removing 'my name is'."""
    said_it = bool(_SAID_NAME.search(text))
    cleaned = _NAME_PREFIX.sub("", text)
    # "Priya, I want to buy" -> "Priya"
    cleaned = re.split(r"[,.;!]|\s+and\s+|\s+i\s+", cleaned, flags=re.IGNORECASE)[0].strip()
    cleaned = re.sub(r"\s+(?:here|speaking)$", "", cleaned, flags=re.IGNORECASE)
    words = cleaned.split()
    if not said_it and any(w.lower() in _NOT_NAME_WORDS for w in words):
        return None
    if not 1 <= len(words) <= 4 or len(cleaned) > 60:
        return None
    if not all(re.fullmatch(r"[^\W\d_]+(?:['\-.][^\W\d_]*)*", w) for w in words):
        return None
    if any(w.lower() in _NOT_NAMES for w in words):
        return None
    return " ".join(w[0].upper() + w[1:] for w in words)
