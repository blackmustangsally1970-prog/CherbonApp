import re


def parse_alsco(text):
    data = {}

    lines = [l.strip() for l in text.splitlines() if l.strip()]

    data["company"] = "Alsco"

    abn_match = re.search(r"ABN[:\s]*([0-9 ]{11,14})", text, re.I)

    if abn_match:
        data["abn"] = abn_match.group(1).replace(" ", "")

    inv_match = re.search(r"\b([A-Z]{2,5}\d{4,10})\b", text)

    if inv_match:
        data["invoice_number"] = inv_match.group(1)

    return data