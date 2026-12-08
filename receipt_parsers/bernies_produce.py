import re


def parse_bernies_produce(text):

    result = {
        "company": "Bernies Produce"
    }

    lines = [line.strip() for line in text.splitlines()]

    for i, line in enumerate(lines):

        if "invoice #:" in line.lower():

            for next_line in lines[i:i+5]:

                m = re.fullmatch(r'\d{7}', next_line)

                if m:
                    result["invoice_number"] = m.group(0)
                    return result

    return result
