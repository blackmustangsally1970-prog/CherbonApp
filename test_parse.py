import json
from app import parse_jotform_payload

sample = {
  "id": "9999",
  "answers": {
    "1": {"type":"control_fullname","text":"Rider 1 full name","answer":{"first":"John","last":"Doe"},"prettyFormat":"John Doe"},
    "2": {"type":"control_fullname","text":"Rider 2 full name","answer":{"first":"Jane","last":"Smith"},"prettyFormat":"Jane Smith"},
    "10": {"type":"control_email","text":"Email","answer":"test@example.com"}
  },
  "created_at": "2026-07-12T00:00:00Z"
}

parsed = parse_jotform_payload(sample, forced_submission_id="TEST", mode="full")
for r in parsed["riders"]:
    print(r.get("rider_index"), r.get("name"), "matches:", len(r.get("matches", [])))
