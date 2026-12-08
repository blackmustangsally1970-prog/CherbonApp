import re


def parse_bernies_produce(text):

    result = {
        "company": "Bernies Produce"
    }

    lines = [line.strip() for line in text.splitlines()]

    # Invoice Number
    for i, line in enumerate(lines):

        if line.lower() == "invoice #:":

            for candidate in lines[i:i+10]:

                if re.fullmatch(r"\d{7}", candidate):
                    result["invoice_number"] = candidate
                    break

            break

    # ABN
    m = re.search(
        r'A\.?B\.?N\.?\s*(\d{2}\s+\d{3}\s+\d{3}\s+\d{3})',
        text,
        re.I
    )

    if m:
        result["abn"] = m.group(1)

    return result