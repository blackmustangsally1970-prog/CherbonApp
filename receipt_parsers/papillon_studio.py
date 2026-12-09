import re


def parse_papillon_studio(text):
    
    print(text)

    result = {
        "company": "Papillon Studio Photography"
    }

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    for line in lines:
        print("LINE:", repr(line))

    # Invoice Number

    for i, line in enumerate(lines):

        if line.lower() == "invoice number":

            for candidate in lines[i:i + 5]:

                m = re.search(
                    r'INV[^\d]*(\d+)',
                    candidate,
                    re.I
                )

                if m:
                    result["invoice_number"] = (
                        f"INV-{m.group(1)}"
                    )
                    break

            break

    m = re.search(
        r'ABN[^\d]*(\d{11})',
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

    for i, line in enumerate(lines):

        if line.lower() == "issue date":

            for candidate in lines[i:i + 5]:

                m = re.fullmatch(
                    r"\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4}",
                    candidate
                )

                if m:
                    result["date"] = candidate
                    result["paid_date"] = candidate
                    break

            break

    # Cherbon defaults

    result["category"] = "weddings"
    result["subfolder"] = "All Inclusive - Papillon"
    result["notes"] = "photographer"

    return result
