# equestrian/helpers.py

def norm(s):
    return (s or "").strip().lower()


def norm_timerange_key(timerange):
    return (
        (timerange or "")
        .replace(" ", "")
        .lower()
    )


def to_proper_case(s):
    if not s:
        return ""

    return " ".join(
        word.capitalize()
        for word in str(s).split()
    )