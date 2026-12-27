"""Turn free text into clean values.

Every function here is plain Python: no LLM, so the same input always gives the
same answer. Each parse_* function returns None when it cannot read the value,
and the chatbot then asks again.
"""

import re

# Outward code (GU5, SW1A), optional spaces, inward code (7AQ)
_POSTCODE = re.compile(r"\b([A-Z]{1,2}\d[A-Z\d]?)\s*(\d[A-Z]{2})\b", re.IGNORECASE)
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
_PHONE = re.compile(r"\+?\(?\d[\d\s().-]*\d")
_AMOUNT = re.compile(
    r"(?<![\d.,])"                                  # do not start inside a number
    r"(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)"           # 1,200,000 or 1.2 or 950
    r"(?:\s*(k|thousand|million|mil|mn|m)\b)?",     # optional unit
    re.IGNORECASE,
)
_MULTIPLIERS = {"k": 1_000, "thousand": 1_000, "m": 1_000_000,
                "mn": 1_000_000, "mil": 1_000_000, "million": 1_000_000}
_PHONE_LIKE = re.compile(r"(?:\+|\b0)\d[\d\s()-]{7,}\d")
_NEGATIVE = re.compile(r"(?:\b(?:minus|negative)\s+|(?<![\w.])-\s?(?<!\s-\s))£?\d[\d,.]*\s*(?:k|m|million|thousand)?\b")
_BELOW = re.compile(r"(?<!no )(?<!not )\b(?:under|below|less than|almost|nearly|just short of)\b")

# "I don't have 1 million", "not 2m": that figure is not their budget
_NEGATED = re.compile(
    r"(?:\bnot|n't|\bdont|\bcant|\bcannot)\s+(?:(?:have|got|afford|spend)\s+)?"
    r"(?:a\s+)?£?\d[\d,.]*\s*(?:k|m|million|thousand)?\b")
_RANGE = re.compile(r"\bbetween\b|\bfrom\b.+\bto\b|(?:\d|k|m|million)\s*(?:-|–|to)\s*£?\d")
_OTHER_CURRENCY = re.compile(r"[$€₹]|\b(?:dollars?|usd|euros?|eur|rupees?|inr|crores?|lakhs?)\b")
_SMALLEST_BARE_AMOUNT = 10_000       # "3" in "3 bedrooms" is not a budget
_LARGEST_AMOUNT = 1_000_000_000      # anything bigger is probably a phone number


def normalise_postcode(text: str) -> str:
    """'gu57aq' or ' GU5  7AQ ' -> 'GU5 7AQ'.

    The last three characters of a full UK postcode are always the second half.
    This only tidies the text; parse_postcode checks that it is valid.
    """
    compact = "".join(text.split()).upper()
    if len(compact) < 5:
        return compact
    return f"{compact[:-3]} {compact[-3:]}"


def parse_postcode(text: str) -> str | None:
    """Find a full UK postcode anywhere in the text.

    If there are several, the last one wins, because people correct themselves.
    A partial postcode such as 'SW3' returns None.
    """
    found = _POSTCODE.findall(text)
    if not found:
        return None
    outward, inward = found[-1]
    return f"{outward} {inward}".upper()


def unclear_amount(text: str) -> bool:
    """Wording the model must not be asked to guess an amount from."""
    low = text.lower()
    return bool(_NEGATIVE.search(low) or _OTHER_CURRENCY.search(low)
                or re.search(r"\bnot\b|n't|\bdont\b|\bcant\b|\bcannot\b", low)
                or len(re.findall(r"\d[\d,.]*\s*(?:k|m|million)\b", low)) > 1)


def valid_budget(amount: int) -> bool:
    """Used to check an amount that came from the model."""
    return _SMALLEST_BARE_AMOUNT <= amount <= _LARGEST_AMOUNT


_NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                 "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
_ONE_TO_TEN = "|".join(_NUMBER_WORDS)
_SPACED = re.compile(r"(?<![\d.,+])\b([1-9]\d{0,2}(?: \d{3})*) 000\b(?![\d.,])")
_WORD_MILLIONS = re.compile(
    rf"\b({_ONE_TO_TEN})( and a half| point five)? (million|mil|m)\b( and a half)?")
_WORD_THOUSANDS = re.compile(rf"\b({_ONE_TO_TEN}) hundred(?: and fifty)? (?:thousand|k)\b")


def _words_to_figures(text: str) -> str:
    """'two and a half million' -> '2.5 million', '1 200 000' -> '1200000'."""
    text = _SPACED.sub(lambda m: m.group(1).replace(" ", "") + "000", text)
    text = _WORD_THOUSANDS.sub(
        lambda m: f"{_NUMBER_WORDS[m.group(1)] * 100 + (50 if 'fifty' in m.group(0) else 0)}k", text)
    text = re.sub(r"\ba million and a half\b", "1.5 million", text)
    text = re.sub(r"\ba couple (?:of )?million\b", "2 million", text)
    return _WORD_MILLIONS.sub(
        lambda m: f"{_NUMBER_WORDS[m.group(1)] + (0.5 if m.group(2) or m.group(4) else 0)} million",
        text)


def parse_budget(text: str) -> int | None:
    """'£1.5m', '1,200,000', '1.2 million', '950k' -> whole pounds.

    A range such as '1 to 2 million' gives the upper figure. Returns None when
    unsure (two unrelated figures, another currency), so the bot asks again.
    """
    if _OTHER_CURRENCY.search(text.lower()):
        return None
    cleaned = _POSTCODE.sub(" ", text.lower())
    cleaned = _PHONE_LIKE.sub(" ", cleaned)        # ignore phone numbers
    cleaned = _NEGATIVE.sub(" ", cleaned)          # "-5 million" is not a budget
    cleaned = _words_to_figures(cleaned)
    cleaned = re.sub(r"\bhalf a million\b", "0.5 million", cleaned)
    cleaned = re.sub(r"\b(?:a|one) million\b", "1 million", cleaned)
    cleaned = _NEGATED.sub(" ", cleaned)

    amounts = []
    for match in _AMOUNT.finditer(cleaned):
        number, unit = match.group(1), match.group(2)
        if unit is None and number.startswith("0"):
            continue                                 # phone numbers start with 0
        value = float(number.replace(",", "")) * _MULTIPLIERS.get(unit, 1)
        if unit is None and value < _SMALLEST_BARE_AMOUNT:
            continue
        if value <= _LARGEST_AMOUNT:
            amounts.append(round(value))

    if not amounts:
        return None
    # Never pick the bigger of two unrelated figures
    if len(set(amounts)) > 1 and not _RANGE.search(cleaned):
        return None
    budget = max(amounts)
    # "under £1m" means less than £1m, so it must not pass a "£1m or more" check
    if _BELOW.search(cleaned):
        budget -= 1
    return budget


def parse_email(text: str) -> str | None:
    """Return the last valid-looking email address in the text."""
    for candidate in reversed(text.split()):
        candidate = candidate.strip("<>()[],;:!?\"'.")
        if ".." not in candidate and _EMAIL.fullmatch(candidate):
            return candidate.lower()
    return None


def parse_phone(text: str) -> str | None:
    """Return the phone number as digits (with + if given).

    The agency has international buyers, so non-UK numbers are accepted.
    """
    for match in reversed(list(_PHONE.finditer(text))):
        raw = match.group()
        international = raw.startswith("+")
        if international:
            raw = raw.replace("(0)", "")             # +44 (0)7700 ... drops the 0
        digits = re.sub(r"\D", "", raw)
        if len(set(digits)) == 1:                    # 0000000000 is not a number
            continue
        if international:
            if 8 <= len(digits) <= 15:
                return f"+{digits}"
        elif digits.startswith("00"):
            if 10 <= len(digits) <= 17:
                return digits
        elif digits.startswith("0"):
            if 10 <= len(digits) <= 11:              # UK numbers
                return digits
        elif 10 <= len(digits) <= 15:
            return digits
    return None


# Wider than parsing needs: hiding too much is safer than sending a number to a model.
# Starts with + or 0 (any spacing or dots), or is a UK mobile typed without the 0.
_PHONE_TO_HIDE = re.compile(
    r"(?<![\w.,£])(?:\+|\(?0)\d?(?:[\s().-]{0,2}\d){7,14}(?!\d)"
    r"|(?<![\w.,£])7\d{3}[\s.-]?\d{3}[\s.-]?\d{3}(?!\d)")


def mask_pii(text: str) -> str:
    """Hide emails and phone numbers before text is sent to a model or a log."""
    text = _EMAIL.sub("[email]", text)
    text = _PHONE_TO_HIDE.sub("[phone]", text)
    return _PHONE_LIKE.sub("[phone]", re.sub(r"\b\d{10,15}\b", "[phone]", text))
