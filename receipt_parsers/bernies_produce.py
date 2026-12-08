import re

def parse_bernies_produce(text):

    result = {
        "company": "Bernies Produce"
    }

    m = re.search(r'Invoice\s*#:\s*(\d+)', text, re.I)

    if m:
        result["invoice_number"] = m.group(1)

    return result