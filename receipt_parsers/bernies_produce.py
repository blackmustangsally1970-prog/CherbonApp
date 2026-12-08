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

    # Totals section

    amounts = re.findall(r'\$([\d,]+\.\d{2})', text)

    if len(amounts) >= 6:

        invoice_subtotal = float(amounts[-6].replace(",", ""))
        delivery = float(amounts[-5].replace(",", ""))
        gst = float(amounts[-4].replace(",", ""))
        total = float(amounts[-3].replace(",", ""))

        result["subtotal"] = f"{invoice_subtotal + delivery:.2f}"
        result["gst"] = f"{gst:.2f}"
        result["total"] = f"{total:.2f}"

    # Date

    m = re.search(r'(\d{1,2}/\d{1,2}/\d{4})', text)

    if m:
        result["date"] = m.group(1)
        result["paid_date"] = m.group(1)

    # Cherbon defaults

    result["account"] = "amex"
    result["category"] = "equestrian"
    result["subfolder"] = "Feed"
    result["notes"] = "feed"

    return result