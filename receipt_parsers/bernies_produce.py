import re


def parse_bernies_produce(text):

    result = {
        "company": "Bernies Produce"
    }

    lines = [line.strip() for line in text.splitlines()]

    for i, line in enumerate(lines):

        if line.lower() == "invoice #:":

            for candidate in lines[i:i+10]:

                if re.fullmatch(r"\d{7}", candidate):
                    result["invoice_number"] = candidate
                    break

            break

    return result