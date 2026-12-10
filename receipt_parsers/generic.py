import re


def parse_receipt(text):

    data = {}

    lines = [
        l.strip()
        for l in text.splitlines()
        if l.strip()
    ]

    joined = "\n".join(lines)

    # GST + Total (PDF style)

    m = re.search(
        r"GST Total\s*\$?(\d+\.\d{2}).*?"
        r"Invoice Total\s*\$?(\d+\.\d{2})",
        joined,
        re.I | re.S
    )

    if m:

        data["gst"] = m.group(1)
        data["total"] = m.group(2)

    else:

        gst = None
        total = None

        for i, line in enumerate(lines):

            low = line.lower()

            # GST

            if "gst" in low:

                for j in range(i, min(i + 5, len(lines))):

                    m = re.search(
                        r"(\d+\.\d{2})",
                        lines[j]
                    )

                    if m:
                        gst = m.group(1)
                        break

            # TOTAL

            elif (
                "invoice total" in low
                or "amount due" in low
                or low.startswith("total")
            ):

                for j in range(i, min(i + 5, len(lines))):

                    m = re.search(
                        r"(\d+\.\d{2})",
                        lines[j]
                    )

                    if m:
                        total = m.group(1)
                        break

        if gst:
            data["gst"] = gst

        if total:
            data["total"] = total

    # INVOICE NUMBER

    inv_match = re.search(
        r"(invoice|inv|invoice no|invoice number)[^\dA-Z]*([A-Z0-9\-]+)",
        text,
        re.I
    )

    if inv_match:
        data["invoice_number"] = inv_match.group(2)

    # ABN

    abn_match = re.search(
        r"ABN[:\s]*([0-9 ]{11,14})",
        text,
        re.I
    )

    if abn_match:
        data["abn"] = (
            abn_match.group(1)
            .replace(" ", "")
        )

    # DATE

    date_match = re.search(
        r"(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4})",
        text
    )

    if date_match:

        data["date"] = date_match.group(1)
        data["paid_date"] = date_match.group(1)

    # COMPANY

    if "alsco" in text.lower():
        data["company"] = "Alsco"

    # FALLBACK INVOICE NUMBER

    inv_match = re.search(
        r"\b([A-Z]{2,5}\d{4,10})\b",
        text
    )

    if inv_match:
        data["invoice_number"] = inv_match.group(1)

    return data