import re


def parse_bernies_produce(text):

    print("=== BERNIES OCR START ===")
    print(text)
    print("=== BERNIES OCR END ===")

    result = {
        "company": "Bernies Produce"
    }

    invoice_patterns = [
        r'Invoice\s*#:\s*(\d+)',
        r'Invoice\s*#\s*(\d+)',
        r'Invoice\s*No\.?\s*(\d+)',
        r'Invoice\s*Number\s*:?\s*(\d+)'
    ]

    for pattern in invoice_patterns:
        m = re.search(pattern, text, re.I)

        if m:
            result["invoice_number"] = m.group(1)
            break

    return result