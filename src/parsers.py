"""Turn free text into clean values. Phase 2 adds budget, phone and email."""


def normalise_postcode(text: str) -> str:
    """'gu57aq' or ' GU5  7AQ ' -> 'GU5 7AQ'.

    The last three characters of a full UK postcode are always the second half.
    This only tidies the text; it does not check that the postcode is valid.
    """
    compact = "".join(text.split()).upper()
    if len(compact) < 5:
        return compact
    return f"{compact[:-3]} {compact[-3:]}"
