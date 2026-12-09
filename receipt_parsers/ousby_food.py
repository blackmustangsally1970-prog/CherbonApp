import re


def parse_ousby_food(text):

    print("OUSBY PARSER HIT")

    result = {
        "company": "Ousby Food"
    }

    m = re.search(
        r'Invoice number\s*([A-Z]+-\d+)',
        text,
        re.I
    )

    if m:
        result["invoice_number"] = m.group(1)

    return result