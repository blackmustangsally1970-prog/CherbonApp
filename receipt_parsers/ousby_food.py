import re


def parse_ousby_food(text):

    print("OUSBY PARSER HIT")
    
    print(text)

    result = {
        "company": "Ousby Food Pty Ltd"
    }

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    # Invoice Number

    for i, line in enumerate(lines):

        if line.lower() == "invoice number":

            for candidate in lines[i:i + 5]:

                m = re.fullmatch(
                    r"INV-\d+",
                    candidate
                )

                if m:
                    result["invoice_number"] = candidate
                    break

            break

    m = re.search(
        r'ABN:\s*(\d{11})',
        text,
        re.I
    )

    if m:
        result["abn"] = m.group(1)

    m = re.search(
        r'Includes GST 10% of\s+([\d,]+\.\d{2})',
        text,
        re.I
    )

    if m:
        result["gst"] = m.group(1).replace(",", "")

    m = re.search(
        r'Amount due\s*\$?\s*([\d,]+\.\d{2})',
        text,
        re.I
    )

    if m:
        result["total"] = m.group(1).replace(",", "")

    if "total" in result and "gst" in result:

        total = float(result["total"])
        gst = float(result["gst"])

        result["subtotal"] = f"{total - gst:.2f}"

    # Issue Date

    m = re.search(
        r'Issue date\s*([0-9]{1,2}\s+[A-Za-z]{3,9}\s+[0-9]{4})',
        text,
        re.I
    )

    if m:
        result["date"] = m.group(1)
        result["paid_date"] = m.group(1)

    # Cherbon defaults

    result["category"] = "weddings"
    result["subfolder"] = "Caterers"
    result["notes"] = "caterer"

    return result
