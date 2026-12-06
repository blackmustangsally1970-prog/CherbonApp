import re

def normalize_name(n):
    return (n or "").strip()

def extract_number(v):
    try:
        s = str(v) if v is not None else ""
        s = re.sub(r"[^\d.]", "", s)
        return float(s) if s else None
    except Exception:
        return None

def parse_jotform_payload_minimal(payload, forced_submission_id=None, mode="light"):
    answers = payload.get("answers", {}) or {}
    submission_id = str(forced_submission_id) if forced_submission_id else str(payload.get("id") or payload.get("submission_id") or "")
    email = ""
    for key, item in answers.items():
        if item.get("type") == "control_email":
            ans = item.get("answer")
            if isinstance(ans, dict):
                email = ans.get("value") or ans.get("text") or ans.get("full") or ""
            else:
                email = ans or ""
            break
    mobile = ""
    mob_field = answers.get("87", {}).get("answer")
    if isinstance(mob_field, dict):
        mobile = mob_field.get("full") or mob_field.get("text") or ""
    else:
        mobile = mob_field or ""
    guardian = answers.get("86", {}).get("answer") or ""
    invite_token = ""
    for key, item in answers.items():
        if item.get("name") == "i_t":
            ans = item.get("answer")
            invite_token = (ans.get("text") if isinstance(ans, dict) else ans) or ""
            break

    age_fields = [k for k, v in answers.items() if v.get("type") in ("control_number","control_dropdown") and "age" in (v.get("text") or "").lower()]
    age_fields = sorted(age_fields, key=lambda x: int(x))
    fullname_fields = [k for k, v in answers.items() if v.get("type")=="control_fullname" and "guardian" not in ((v.get("text") or "").lower()) and "rider" in ((v.get("text") or "").lower())]
    fullname_fields = sorted(fullname_fields, key=lambda x: int(x))
    height_fields = sorted([k for k, v in answers.items() if "height" in (v.get("text") or "").lower()], key=lambda x: int(x))
    weight_fields = sorted([k for k, v in answers.items() if "weight" in (v.get("text") or "").lower()], key=lambda x: int(x))
    notes_fields = sorted([k for k, v in answers.items() if "notes" in (v.get("text") or "").lower()], key=lambda x: int(x))

    riders = []
    for idx, fullname_key in enumerate(fullname_fields):
        item = answers.get(fullname_key)
        if not item:
            continue
        pretty = item.get("prettyFormat")
        if pretty:
            raw_name = pretty
        else:
            ans = item.get("answer") or {}
            raw_name = f"{ans.get('first','')} {ans.get('last','')}".strip()
        name = normalize_name(raw_name)
        if not name:
            continue
        age_key = age_fields[idx] if idx < len(age_fields) else None
        age = answers.get(age_key, {}).get("answer") if age_key else None
        height_key = height_fields[idx] if idx < len(height_fields) else None
        weight_key = weight_fields[idx] if idx < len(weight_fields) else None
        notes_key = notes_fields[idx] if idx < len(notes_fields) else None
        height_val = answers.get(height_key, {}).get("answer") if height_key else None
        weight_val = answers.get(weight_key, {}).get("answer") if weight_key else None
        notes_val = answers.get(notes_key, {}).get("answer") if notes_key else ""
        rider = {
            "name": name,
            "age": age,
            "guardian": guardian,
            "mobile": mobile,
            "email": email,
            "height_cm": extract_number(height_val),
            "weight_kg": extract_number(weight_val),
            "notes": notes_val or "",
            "matches": [],
            "jotform_submission_id": submission_id,
            "invite_token": invite_token,
        }
        rider["rider_index"] = idx + 1
        rider["fullname_key"] = fullname_key
        rider["age_key"] = age_key
        rider["height_key"] = height_key
        rider["weight_key"] = weight_key
        rider["notes_key"] = notes_key
        riders.append(rider)
    return {"riders": riders, "disclaimer": None, "submission_id": submission_id, "guardian": guardian, "email": email, "mobile": mobile}

if __name__ == "__main__":
    sample = {
      "id": "9999",
      "answers": {
        "1": {"type":"control_fullname","text":"Rider 1 full name","answer":{"first":"John","last":"Doe"},"prettyFormat":"John Doe"},
        "2": {"type":"control_fullname","text":"Rider 2 full name","answer":{"first":"Jane","last":"Smith"},"prettyFormat":"Jane Smith"},
        "10": {"type":"control_email","text":"Email","answer":"test@example.com"}
      },
      "created_at": "2026-07-12T00:00:00Z"
    }
    parsed = parse_jotform_payload_minimal(sample, forced_submission_id="TEST", mode="light")
    for r in parsed["riders"]:
        print(r.get("rider_index"), r.get("name"), "matches:", len(r.get("matches", [])))
