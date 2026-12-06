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

    for i, line in enumerate(lines):

        low = line.lower()

        if "sub total" in low:

            amounts = []

            for j in range(i, min(i + 10, len(lines))):

                m = re.search(r"(\d+\.\d{2})", lines[j])

                if m:
                    amounts.append(m.group(1))

            if amounts:
                data["subtotal"] = amounts[0]

        elif "invoice total" in low:

            amounts = []

            for j in range(i, min(i + 10, len(lines))):

                m = re.search(r"(\d+\.\d{2})", lines[j])

                if m:
                    amounts.append(m.group(1))

            if len(amounts) >= 2:
                data["gst"] = amounts[-2]
                data["total"] = amounts[-1]

            elif len(amounts) == 1:
                data["total"] = amounts[0]

            date_match = re.search(
                r"Invoice Date:\s*([0-9]{1,2}\s+[A-Za-z]{3}\s+[0-9]{4})",
                text,
                re.I
            )

            if date_match:
                data["date"] = date_match.group(1)

    return data