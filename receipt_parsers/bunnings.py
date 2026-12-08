import re


def parse_bunnings(text):
    print("***** BUNNINGS PARSER CALLED *****")
    data = {}

    lines = [l.strip() for l in text.splitlines() if l.strip()]

    # Company
    data["company"] = "Bunnings"

    # ABN
    abn_match = re.search(
        r"ABN[:\s]*([0-9 ]{11,14})",
        text,
        re.I
    )

    if abn_match:
        data["abn"] = abn_match.group(1).replace(" ", "")

    # Invoice Number
    inv_match = re.search(
        r"Invoice Number Details:\s*([0-9/]+)",
        text,
        re.I
    )

    if inv_match:
        data["invoice_number"] = inv_match.group(1)

    # Date
    date_match = re.search(
        r"(\d{1,2}/\d{1,2}/\d{4})",
        text
    )

    if date_match:
        data["date"] = date_match.group(1)

    # GST
    gst_match = re.search(
        r"GST.*?(\d+\.\d{2})",
        text,
        re.I
    )

    if gst_match:
        data["gst"] = float(gst_match.group(1))

    # Total
    total_match = re.search(
        r"TOTAL.*?(\d+\.\d{2})",
        text,
        re.I
    )

    if total_match:
        data["total"] = float(total_match.group(1))

    # Calculate subtotal
    if (
        isinstance(data.get("total"), (int, float))
        and isinstance(data.get("gst"), (int, float))
    ):
        data["subtotal"] = round(
            data["total"] - data["gst"],
            2
        )

    # Cherbon defaults
    data["account"] = "Bendigo MC"
    data["category"] = "equestrian"
    data["subfolder"] = "Gen Maintenance"

    if "date" in data:
        data["paid_date"] = data["date"]

    return data