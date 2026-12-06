from receipt_parsers.generic import parse_receipt
from receipt_parsers.alsco import parse_alsco


def parse_by_vendor(vendor, text):

    if not vendor:
        return parse_receipt(text)

    handlers = {
        "ALSCO": parse_alsco,
    }

    parser = handlers.get(vendor.name.upper())

    if parser:
        return parser(text)

    return parse_receipt(text)