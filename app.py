from extensions import db
from flask_migrate import Migrate

from flask import (
    Flask, render_template, request, redirect, url_for,
    send_file, make_response, after_this_request, flash,
    jsonify, current_app, Response, session, abort
)

from flask_login import LoginManager, current_user
from flask_login import login_user
from decimal import Decimal
from playwright.async_api import async_playwright
from services.disclaimers.engine import finalize_submission
from services.disclaimers.parser import parse_jotform_payload
from services.disclaimers.name_tools import (
    smart_proper_name,
    generate_unique_client_name,
    log_disclaimer_processed
)
from receipt_parsers.generic import parse_receipt
from receipt_parsers.dispatcher import parse_by_vendor

from pdfminer.high_level import extract_text as pdf_extract_text
from collections import defaultdict
from collections import Counter
from config import Config
from datetime import timedelta
from werkzeug.utils import secure_filename
from datetime import datetime

# ⭐ GLOBAL MODEL IMPORTS — required for wrappers + global functions
from models import (
    Account,
    AccountEmployeeMap,
    BlockoutDate,
    BlockoutRange,
    Client,
    CourseEnrolment,
    CourseReference,
    CourseFormSubmission,
    DisclaimerState,
    DailyEvent,
    Farrier,
    FarrierService,
    FarrierSmsLog,
    GeneralEnquirySubmission,
    GroupPricing,
    Horse,
    UpgradeItem,
    IncomingSubmission,
    Lesson,
    LessonBlockTag,
    LessonChangeLog,
    LessonInvite,
    LessonTeacherTag,
    Receipt,
    ShoeingType,
    SmsLog,
    Teacher,
    TeacherBlock,
    TeacherGridOverride,
    TeacherHorse,
    TeacherSlot,
    TeacherTime,
    Term,
    Time,
    TrailRideSubmission,
    Users,
    Employee,
    WeddingPricing,
    WeddingExpensesTemplate,
    FixedExpenses, 
    FormulaExpenses,  
    WaitStaffPricing,
    VendorProfile,
    EmployeeHours
)




# Core libs
import os
import io
import re
import json
import hashlib
import pytz
import secrets
import shutil
import string
import tempfile
import time
import subprocess
import unicodedata
import openpyxl
import requests
import base64

from datetime import date, datetime, time, timedelta
from functools import lru_cache, wraps
from urllib.parse import urlencode
from zoneinfo import ZoneInfo
from pdf2image import convert_from_path
from markupsafe import Markup, escape
from sqlalchemy import func, text, or_
from sqlalchemy.orm import joinedload
from sqlalchemy import extract
import pytesseract
from PIL import Image

# Tell pytesseract where the binary is
pytesseract.pytesseract.tesseract_cmd = "/usr/local/bin/tesseract"

# Third‑party libs
import requests
import clicksend_client
from clicksend_client import SmsMessage
from clicksend_client.rest import ApiException

# Conditional imports
if os.environ.get("DISABLE_WEASYPRINT") != "1":
    from weasyprint import HTML
else:
    HTML = None

if os.environ.get("DISABLE_PLAYWRIGHT") != "1":
    from playwright.sync_api import sync_playwright
else:
    sync_playwright = None

# Security helpers
from werkzeug.security import generate_password_hash, check_password_hash

# Custom helpers
from helpers_jf import (
    extract_riders_from_submission,
    get_main_contact_fields,
    TRAIL_FORM_ID,
    GENERAL_ENQUIRY_FORM_ID,       # ⭐ already added
    parse_general_enquiry_payload  # ⭐ already added
)



BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_ROOT = os.path.join(BASE_DIR, "lesson_logs")
os.makedirs(LOG_ROOT, exist_ok=True)

WEDDING_SMS_ROOT = os.path.join(BASE_DIR, "weddingsms")
os.makedirs(WEDDING_SMS_ROOT, exist_ok=True)

CSV_ROOT = os.path.join(BASE_DIR, "csv")
os.makedirs(CSV_ROOT, exist_ok=True)


@lru_cache(maxsize=1)
def get_static_clients():
    return db.session.query(Client).order_by(Client.full_name).all()

@lru_cache(maxsize=1)
def get_static_horses():
    return db.session.query(Horse).order_by(Horse.horse).all()

@lru_cache(maxsize=1)
def get_static_times():
    return db.session.query(Time).order_by(Time.timerange).all()

@lru_cache(maxsize=1)
def get_static_teachers():
    return db.session.query(Teacher).order_by(Teacher.teacher).all()

@lru_cache(maxsize=1)
def get_static_teacher_time():
    return db.session.query(TeacherTime).order_by(
        TeacherTime.teacher_key,
        TeacherTime.weekday,
        TeacherTime.time
    ).all()


# -------------------------
# HELPERS
# -------------------------



def log_payment_received(client_name, amount):
    from datetime import datetime

    try:
        log_date = datetime.now().strftime("%Y-%m-%d")
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        log_path = os.path.join(
            LOG_ROOT,
            f"payments_{log_date}.log"
        )

        with open(log_path, "a", encoding="utf-8") as f:
            f.write(
                f"{timestamp} | {client_name} | ${float(amount):.2f}\n"
            )

    except Exception as e:
        print(f"[PAYMENT LOG ERROR] {e}")

def get_price_for(wedding_type, guest_count):
    rows = WeddingPricing.query.filter_by(wedding_type=wedding_type).all()
    for r in rows:
        if r.guest_min <= guest_count <= r.guest_max:
            return r.total_price
    return None

def build_comparison_table(wedding_type, setup):
    guest_tiers = [40,50,60,70,80,90,100,110,120,130,140,150,160,170,180,190,200,225,250]

    rows = []

    for guests in guest_tiers:
        price = get_price_for(wedding_type, guests)
        if price is None:
            continue

        income = price
        expenses = setup.total_expenses()
        gst = income * 0.10
        net_profit = income - expenses
        margin = round((net_profit / income) * 100, 2)

        rows.append({
            "guests": guests,
            "income": round(income, 2),
            "expenses": round(expenses, 2),
            "gst": round(gst, 2),
            "net_profit": round(net_profit, 2),
            "margin": margin
        })

    return rows


def create_thumbnail(input_path, output_path):
    # PDF → JPG
    if input_path.lower().endswith(".pdf"):
        pages = convert_from_path(input_path, poppler_path="/usr/bin")
        img = pages[0]
    else:
        img = Image.open(input_path)

    # Resize to max 800px width
    img.thumbnail((800, 800))
    img.save(output_path, "JPEG", quality=85)


def extract_text(path):
    poppler_path = "/usr/bin"

    if path.lower().endswith(".pdf"):

        try:
            # Try direct PDF text extraction first
            text = pdf_extract_text(path)

            if text and len(text.strip()) > 50:

                with open("/home/ec2-user/ocr_dump.txt", "w") as f:
                    f.write(text)

                return text

        except Exception as e:
            print(f"PDF extraction failed: {e}")

        # Fallback to OCR if PDF text extraction fails
        pages = convert_from_path(path, poppler_path=poppler_path)
        img = pages[0]

    else:
        img = Image.open(path)

    text = pytesseract.image_to_string(img)

    with open("/home/ec2-user/ocr_dump.txt", "w") as f:
        f.write(text)

    return text

def identify_vendor(text):
    print("***** IDENTIFY_VENDOR DEBUG ACTIVE *****")
    """
    Attempt to match OCR text to a known vendor.
    Returns VendorProfile or None.
    """

    if not text:
        return None

    text_lower = text.lower()

    vendors = VendorProfile.query.filter_by(
        active=True
    ).all()

    for vendor in vendors:

        score = 0

        keywords = [
            vendor.keyword1,
            vendor.keyword2,
            vendor.keyword3
        ]

        print(f"\nCHECKING: {vendor.name}")

        for keyword in keywords:

            if not keyword:
                continue

            if keyword.lower() in text_lower:

                score += 1

                print(
                    f"MATCH: {keyword} "
                    f"(score={score})"
                )

            else:

                print(
                    f"MISS: {keyword}"
                )

        print(
            f"FINAL SCORE FOR "
            f"{vendor.name}: {score}"
        )

        if score >= 2:

            print(
                f"VENDOR FOUND: "
                f"{vendor.name}"
            )

            return vendor

    print("VENDOR NOT FOUND")

    return None

def generate_unique_client_name(base_name):
    counter = 2
    while True:
        candidate = f"{base_name} ({counter})"
        exists = db.session.query(Client).filter_by(full_name=candidate).first()
        if not exists:
            return candidate
        counter += 1


def parse_any_date(d):
    if not d:
        return None

    d = d.strip()
    d = d.replace("Sept", "Sep")

    # All formats we want to support
    formats = [
        "%d/%m/%Y",  # 18/06/2026
        "%d/%m/%y",  # 18/06/26
        "%Y-%m-%d",  # 2026-06-18
        "%d-%m-%Y",  # 18-06-2026
        "%d-%m-%y",  # 18-06-26
        "%d %b %Y",  # 18 Jun 2026
        "%d %B %Y",  # 18 June 2026
        "%Y/%m/%d",  # 2026/06/18
        "%m/%d/%Y",  # 06/18/2026 (rare but possible)
        "%m/%d/%y",  # 06/18/26
    ]

    for fmt in formats:
        try:
            return datetime.strptime(d, fmt).date()
        except:
            pass

    # If nothing matched, return None instead of exploding
    return None


def calculate_fy_from_paid(date):
    year = date.year
    if date.month >= 7:
        return f"{year}-{year+1}"
    else:
        return f"{year-1}-{year}"

def calculate_fy(date):
    year = date.year
    if date.month >= 7:
        return f"{year}-{year+1}"
    else:
        return f"{year-1}-{year}"

def get_group_pricing(group_priv):
    """Return the pricing row for a given group_priv, or None."""
    return GroupPricing.query.filter_by(group_priv=group_priv).first()

def calculate_price(group_priv, ftor, frequency, rider_name, approved_submissions):
    """
    Core pricing engine:
    - sibling discount removed
    - two-course discount removed
    - always use base pricing tier
    """
    gp = get_group_pricing(group_priv)
    if not gp:
        return None

    # Always use base pricing
    weekly = gp.weekly_price
    fortnightly = gp.fortnightly_price
    full = gp.full_price

    if ftor == "FT":
        return full
    if frequency == "W":
        return weekly
    if frequency == "F":
        return fortnightly

    return None


def get_incomplete_days(employee_id):
    sql = """
        SELECT work_date, sign_in, sign_out
        FROM employee_hours
        WHERE employee_id = %s
          AND work_date < CURRENT_DATE
          AND (sign_in IS NULL OR sign_out IS NULL)
        ORDER BY work_date DESC;
    """
    cur = mysql.connection.cursor()
    cur.execute(sql, (employee_id,))
    rows = cur.fetchall()
    cur.close()
    return rows

def get_active_term():
    return Term.query.filter_by(active=True).first()


def build_term_weeks(term):
    """
    Returns a list of 10 week-start dates based on the term start date
    and the week pattern (Sun-Sat or Mon-Sun).
    """

    start = term.start_date

    # Determine week start offset
    if term.week_pattern == "Sun-Sat":
        desired_weekday = 6  # Sunday = 6 in Python's weekday() (Mon=0)
    else:
        desired_weekday = 0  # Monday = 0

    # Shift start date to the correct week boundary
    offset = (start.weekday() - desired_weekday) % 7
    week1 = start - timedelta(days=offset)

    # Build 10 weeks
    return [week1 + timedelta(weeks=i) for i in range(10)]


def get_day_offset(day_name):
    """
    Convert course.day_of_week into Python weekday offset.
    Python: Monday=0 ... Sunday=6
    """
    mapping = {
        "Monday": 0,
        "Tuesday": 1,
        "Wednesday": 2,
        "Thursday": 3,
        "Friday": 4,
        "Saturday": 5,
        "Sunday": 6
    }
    return mapping.get(day_name, 0)


def recalc_submission_price(submission, approved_submissions):
    course = CourseReference.query.filter_by(
        course_code=submission.current_course
    ).first()
    if not course:
        return

    new_price = calculate_price(
        group_priv = course.group_priv,
        ftor = submission.ftor,
        frequency = submission.frequency,
        rider_name = submission.rider_name,
        approved_submissions = approved_submissions
    )

    if new_price is not None:
        submission.price = new_price



def get_pricing_lookup():
    lookup = {}
    rows = GroupPricing.query.all()
    for p in rows:
        lookup[p.group_priv] = p
    return lookup





def fy_week1_monday(year):
    fy_start = date(year, 7, 1)
    return fy_start - timedelta(days=fy_start.weekday())

def build_fy_weeks(year):
    from datetime import date, timedelta

    # 1 July of the FY
    fy_start_date = date(year, 7, 1)

    # Monday of the week containing 1 July
    start_of_fy = fy_start_date - timedelta(days=fy_start_date.weekday())

    # 1 July of next FY
    next_fy_start_date = date(year + 1, 7, 1)

    # Monday of the week containing next FY's 1 July
    next_fy_monday = next_fy_start_date - timedelta(days=next_fy_start_date.weekday())

    weeks = []
    wk = 1
    current = start_of_fy

    while current < next_fy_monday:
        start = current
        end = current + timedelta(days=6)

        weeks.append({
            "week_number": wk,
            "start": start,
            "end": end
        })

        wk += 1
        current += timedelta(days=7)

    return weeks

def build_daily_summary(selected_fy):
    from collections import defaultdict

    # Parse FY
    fy_start_year = int(selected_fy.split("-")[0])
    fy_end_year   = int(selected_fy.split("-")[1])

    start_date = datetime(fy_start_year, 7, 1).date()
    end_date   = datetime(fy_end_year, 6, 30).date()

    # Running totals
    weekly_running = 0
    ytd_total = 0

    # Weekly attendance counters
    weekly_y = 0
    weekly_c = 0
    weekly_n = 0

    daily_data = []

    # Loop through every day in FY
    current = start_date
    while current <= end_date:

        # Reset weekly totals on Sunday
        if current.weekday() == 6:  # Sunday
            weekly_running = 0
            weekly_y = 0
            weekly_c = 0
            weekly_n = 0

        # Sum payments for the day
        payment_sum = (
            db.session.query(func.sum(Lesson.payment))
            .filter(
                Lesson.lesson_date == current,
                Lesson.payment.isnot(None)
            )
            .scalar()
        ) or 0

        weekly_running += payment_sum

        # Attendance counts
        y_count = (
            db.session.query(func.count(Lesson.lesson_id))
            .filter(
                Lesson.lesson_date == current,
                Lesson.attendance == "Y"
            )
            .scalar()
        ) or 0

        c_count = (
            db.session.query(func.count(Lesson.lesson_id))
            .filter(
                Lesson.lesson_date == current,
                Lesson.attendance == "C"
            )
            .scalar()
        ) or 0

        n_count = (
            db.session.query(func.count(Lesson.lesson_id))
            .filter(
                Lesson.lesson_date == current,
                Lesson.attendance == "N"
            )
            .scalar()
        ) or 0

        # Add to weekly attendance totals
        weekly_y += y_count
        weekly_c += c_count
        weekly_n += n_count

        # Weekly + YTD totals only on Saturday or 30 June
        if current.weekday() == 5 or current == end_date:
            running_total_display = weekly_running
            ytd_total += weekly_running
            ytd_display = ytd_total

            weekly_y_display = weekly_y
            weekly_c_display = weekly_c
            weekly_n_display = weekly_n
        else:
            running_total_display = None
            ytd_display = None

            weekly_y_display = None
            weekly_c_display = None
            weekly_n_display = None

        # Append row
        daily_data.append({
            "date": current,
            "payment": payment_sum,
            "y": y_count,
            "c": c_count,
            "n": n_count,

            "weekly_y": weekly_y_display,
            "weekly_c": weekly_c_display,
            "weekly_n": weekly_n_display,

            "running_total_display": running_total_display,
            "ytd_display": ytd_display,

            "is_saturday": (current.weekday() == 5)
        })

        # Next day
        current += timedelta(days=1)

    return daily_data

def recalc_all_lessons():
    from sqlalchemy import distinct

    # Get all unique clients
    clients = db.session.query(distinct(Lesson.client)).all()
    clients = [c[0] for c in clients if c[0]]

    for client in clients:
        recalc_client_cascade(client)

    db.session.commit()


def recalc_client_cascade(client_name: str):
    lessons = (
        Lesson.query
        .filter_by(client=client_name)
        .order_by(
            db.func.date(Lesson.lesson_date).asc(),
            Lesson.lesson_id.asc()
        )
        .all()
    )

    first = True
    running_balance = 0

    for l in lessons:
        price = l.price_pl or 0
        payment = l.payment or 0
        adjust = l.adjust or 0
        att = (l.attendance or '').strip().upper()

        # FIRST LESSON → PRESERVE IMPORTED carry_fwd
        if first:
            carry = l.carry_fwd or 0
            first = False
        else:
            carry = running_balance

        balance = carry + payment + adjust

        if att in ['Y', 'N']:
            balance -= price

        l.carry_fwd = carry
        l.balance = balance

        running_balance = balance

    db.session.commit()



# -------------------------
#   Helper Functions
# -------------------------

def clean_name(name: str) -> str:
    if not name:
        return ""

    # Trim and collapse multiple spaces
    name = " ".join(name.split())

    # Insert spaces before capital letters (CamelCase fix)
    name = re.sub(r"(?<!^)(?=[A-Z])", " ", name)

    # Proper case
    name = name.title()

    return name


def strip_old_spans(text):
    if not text:
        return ""
    # Remove ANY real <span ...> or </span> tags
    text = re.sub(r"</?span[^>]*>", "", text, flags=re.IGNORECASE)
    # Remove ANY escaped &lt;span ...&gt; or &lt;/span&gt; tags
    text = re.sub(r"&lt;/?span[^&]*&gt;", "", text, flags=re.IGNORECASE)
    return text

def highlight(text, query):
    if not text:
        return ""
    if not query:
        # Just escape the raw text safely
        return Markup(escape(text))

    # 1) Strip any old spans (real or escaped)
    clean = strip_old_spans(text)

    # 2) Case-insensitive search on the raw text
    lower_clean = clean.lower()
    lower_q = query.lower()

    start = lower_clean.find(lower_q)
    if start == -1:
        # No match: just escape safely
        return Markup(escape(clean))

    end = start + len(query)

    # 3) Split into parts
    before = clean[:start]
    match = clean[start:end]
    after = clean[end:]

    # 4) Escape each part, but wrap the MATCH in a span
    before_safe = escape(before)
    match_safe = escape(match)
    after_safe = escape(after)

    return Markup(
        f"{before_safe}<span class='hl'>{match_safe}</span>{after_safe}"
    )

def login_required(f):
    @wraps(f)
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return wrapper

def log_admin_action(action):
    user = session.get("username") or "system"
    uid  = session.get("user_id") or "?"
    ts   = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with open("admin_actions.log", "a") as f:
        f.write(f"[{ts}] by {user} (ID {uid}) | {action}\n")


def role_required(*roles):
    def decorator(f):
        @wraps(f)
        def wrapper(*args, **kwargs):
            user_id = session.get("user_id")
            user = Account.query.get(user_id) if user_id else None

            if not user or user.role not in roles:
                return "Access denied", 403

            return f(*args, **kwargs)
        return wrapper
    return decorator

def match_existing_client(name, phone, email):
    q = Client.query

    # Normalise
    name = name.strip().lower() if name else None
    phone = phone.strip() if phone else None
    email = email.strip().lower() if email else None

    matches = []

    if name:
        matches += q.filter(db.func.lower(Client.full_name) == name).all()

    if phone:
        matches += q.filter(Client.mobile == phone).all()

    if email:
        matches += q.filter(db.func.lower(Client.email_primary) == email).all()

    # Remove duplicates using correct PK
    unique = {m.client_id: m for m in matches}.values()

    return list(unique)


def generate_financial_years(start_year=2022):
    from datetime import date

    today = date.today()

    # Determine current FY based on Australian FY (1 July – 30 June)
    if today.month >= 7:
        current_fy_start = today.year
    else:
        current_fy_start = today.year - 1

    # Build list from start_year up to next FY
    fy_list = []
    for y in range(start_year, current_fy_start + 2):
        fy_list.append(f"{y}-{y+1}")

    return fy_list

def get_sundays_for_financial_year(fy_string):
    start_year, end_year = map(int, fy_string.split("-"))

    fy_start = datetime(start_year, 7, 1)
    fy_end = datetime(end_year, 6, 30)

    # Find the first Sunday on or before FY start
    first_sunday = fy_start - timedelta(days=fy_start.weekday() + 1 if fy_start.weekday() != 6 else 0)

    sundays = []
    current = first_sunday

    while current <= fy_end:
        sundays.append(current.date())
        current += timedelta(days=7)

    return sundays


def get_week_window(sunday_date):
    from datetime import timedelta
    start = sunday_date
    end = sunday_date + timedelta(days=6)
    return start, end


def build_weekly_summary(sundays, selected_fy):
    from collections import defaultdict

    weekly_data = []
    running_total = 0

    # Map Python weekday() → our summary columns
    day_map = {
        6: "sun",
        0: "mon",
        1: "tue",
        2: "wed",
        3: "thu",
        4: "fri",
        5: "sat"
    }

    fy_start_year = int(selected_fy.split("-")[0])
    fy_end_year = int(selected_fy.split("-")[1])

    fy_start = datetime(fy_start_year, 7, 1).date()
    fy_end   = datetime(fy_end_year, 6, 30).date()

    for s in sundays:
        week_start, week_end = get_week_window(s)

        # Clamp to FY boundaries
        if week_start < fy_start:
            week_start = fy_start
        if week_end > fy_end:
            week_end = fy_end

        # ⭐ NEW: Calculate week ending (Saturday)
        week_ending = week_start + timedelta(days=6)


        # Attendance counts
        y_count = (
            db.session.query(func.count(Lesson.lesson_id))
            .filter(
                Lesson.lesson_date.between(week_start, week_end),
                Lesson.attendance == "Y"
            )
            .scalar()
        ) or 0

        n_count = (
            db.session.query(func.count(Lesson.lesson_id))
            .filter(
                Lesson.lesson_date.between(week_start, week_end),
                Lesson.attendance == "N"
            )
            .scalar()
        ) or 0

        c_count = (
            db.session.query(func.count(Lesson.lesson_id))
            .filter(
                Lesson.lesson_date.between(week_start, week_end),
                Lesson.attendance == "C"
            )
            .scalar()
        ) or 0

        # ⭐ DAILY BREAKDOWN (Sun → Sat)
        day_totals = defaultdict(float)

        lessons_in_week = Lesson.query.filter(
            Lesson.lesson_date.between(week_start, week_end),
            Lesson.payment.isnot(None)
        ).all()

        for l in lessons_in_week:
            dow = l.lesson_date.weekday()  # 0=Mon ... 6=Sun
            key = day_map.get(dow)
            if key:
                day_totals[key] += l.payment or 0

        # ⭐ Weekly + YTD totals
        weekly_total = sum(day_totals.values())
        running_total += weekly_total

        weekly_data.append({
            "week_start": week_start,
            "week_ending": week_ending,   # ⭐ NEW FIELD

            # Daily totals
            "sun": day_totals["sun"],
            "mon": day_totals["mon"],
            "tue": day_totals["tue"],
            "wed": day_totals["wed"],
            "thu": day_totals["thu"],
            "fri": day_totals["fri"],
            "sat": day_totals["sat"],

            # Totals
            "weekly_total": weekly_total,
            "ytd_total": running_total,

            # Attendance
            "y": y_count,
            "n": n_count,
            "c": c_count,

        })

    # ⭐ Mark highest and lowest attendance weeks
    if weekly_data:
        max_att = max(w["y"] for w in weekly_data)
        min_att = min(w["y"] for w in weekly_data)

        for w in weekly_data:
            w["is_max_attendance"] = (w["y"] == max_att)
            w["is_min_attendance"] = (w["y"] == min_att)

    return weekly_data


def log_lesson_changes(changes, user="system"):
    from datetime import datetime

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_date = datetime.now().strftime("%Y-%m-%d")
    log_path = os.path.join(LOG_ROOT, f"lesson_changes_{log_date}.log")

    # Separate lesson and client keys
    lesson_ids = [lid for lid in changes if isinstance(lid, int)]
    client_ids = [int(str(k).split("_")[1]) for k in changes if str(k).startswith("client_")]

    lessons = db.session.query(Lesson).filter(Lesson.lesson_id.in_(lesson_ids)).all()
    clients = db.session.query(Client).filter(Client.client_id.in_(client_ids)).all()

    # 🔑 keep both client name and lesson date
    lesson_lookup = {
        lesson.lesson_id: (lesson.client, lesson.lesson_date)
        for lesson in lessons
    }
    client_lookup = {client.client_id: client.full_name for client in clients}

    try:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"[{ts}] by {user}\n")
            for key in sorted(changes, key=lambda x: str(x)):
                if str(key).startswith("client_"):
                    cid = int(str(key).split("_")[1])
                    client = client_lookup.get(cid, f"Client {cid}")
                    lesson_date = ""   # no specific lesson date for client notes
                else:
                    client, lesson_date = lesson_lookup.get(key, (f"Lesson {key}", None))

                fields = changes[key]
                client_fmt = f"{client:<35}"
                date_fmt = lesson_date.strftime("%Y-%m-%d") if lesson_date else "—"

                parts = []
                if "payment" in fields:
                    old, new = fields["payment"]

                    # Normalize formatting
                    old_clean = (old or "").strip().replace("$", "")
                    new_clean = (new or "").strip().replace("$", "")

                    # Always log payment saves
                    parts.append(f"payment saved: '{new_clean}' (old was '{old_clean}')")
                if "attendance" in fields:
                    old, new = fields["attendance"]
                    if old != new:
                        parts.append(f"attendance: '{old}' -> '{new}'")
                if "horse" in fields:
                    old, new = fields["horse"]
                    if old != new:
                        parts.append(f"horse: '{old}' -> '{new}'")
                if "notes" in fields:
                    old, new = fields["notes"]
                    if (old or '').strip() != (new or '').strip():
                        parts.append(f"notes: '{old}' -> '{new}'")

                if parts:
                    # ✅ now includes lesson date
                    f.write(f"  {client_fmt} | {date_fmt} | " + " | ".join(parts) + "\n")
            f.write("\n")
    except Exception as e:
        print(f"Log write failed: {e}")


def parse_start(tframe):
    """
    Safely extract start time in minutes from 'HH:MM - HH:MM'.
    Returns a large number for invalid/missing times so they sort last.
    NEVER crashes.
    """
    try:
        if not tframe:
            return 99999
        tframe = tframe.replace("–", "-").replace("—", "-")
        start = tframe.split("-")[0].strip()
        if ":" not in start:
            return 99999
        h, m = start.split(":")
        return int(h) * 60 + int(m)
    except:
        return 99999

def group_blocks(rows):
    blocks = defaultdict(list)

    for r in rows:
        # Give Camp a stable time key
        time_key = r["time_frame"] or ("Camp" if r["lesson_type"] == "Camp" else "")
        key = (time_key, r["lesson_type"], r["group_priv"])
        blocks[key].append(r)

    grouped = []
    for (time, ltype, gp), riders in sorted(
        blocks.items(),
        key=lambda k: (
            -1 if k[0][0] in ["Camp", "", None] else parse_start(k[0][0])
        )
    ):
        grouped.append({
            "time": time,
            "lesson_type": ltype,
            "group_priv": gp,
            "riders": sorted(riders, key=lambda x: x["client_name"].lower())
        })

    return grouped


def log_wedding_sms(result, message):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines = []

    for num in result.get("sent_numbers", []):
        lines.append(f"{timestamp} | SENT | {num} | {message}")

    for num in result.get("skipped_numbers", []):
        lines.append(f"{timestamp} | SKIPPED | {num} | {message}")

    for num in result.get("failed_numbers", []):
        lines.append(f"{timestamp} | FAILED | {num} | {message}")

    with open("wedding_sms_log.txt", "a", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")


def parse_dt(dt_str):
    return datetime.strptime(dt_str, "%Y-%m-%dT%H:%M")

def normalize_name_for_lookup(name: str) -> str:
    """
    Normalize a client name for accent-insensitive lookup.
    - Keeps original spelling intact in DB/UI
    - Strips diacritics for search keys
    - Lowercases and removes spaces
    """
    if not name:
        return ""
    # Normalize to NFKD form (decompose accents)
    nfkd = unicodedata.normalize("NFKD", name)
    # Strip combining marks (accents/diacritics)
    stripped = "".join(c for c in nfkd if not unicodedata.combining(c))
    # Lowercase and remove spaces for consistent lookup
    return stripped.lower().replace(" ", "")


def log_admin_action(action, user="system"):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_date = datetime.now().strftime("%Y-%m-%d")
    log_path = os.path.join(LOG_ROOT, f"admin_actions_{log_date}.log")



    try:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"[{ts}] by {user} | {action}\n")
    except Exception as e:
        print(f"Admin log write failed: {e}")


def find_matching_clients(name):
    cleaned = name.strip().lower()
    return Clients.query.filter(
        db.func.lower(Clients.name) == cleaned
    ).all()

# ---------------------------------------------------------
# HELPERS (NO INDENT)
# ---------------------------------------------------------

def build_lesson_from_payload(l, client_id, client_name=""):
    lesson_type_raw = (l.get("type") or "").strip()
    lesson_type_norm = lesson_type_raw.lower()

    # Base fields from payload
    time_val   = l.get("time")
    date_val   = l.get("date")
    group_priv = l.get("grouppriv")
    price_val  = l.get("price")

    # --- CAMP mimics VOUCHER CR EXACTLY ---
    if lesson_type_norm in ("camp", "voucher cr", "voucher_cr", "vouchercr"):
        time_val   = ""          # Voucher CR uses empty time
        group_priv = "P"         # Voucher CR uses P
        attendance = "Pending"
        horse      = ""
        payment    = None

    else:
        attendance = "Pending"
        horse      = ""
        payment    = None

    return Lesson(
        lesson_date = date_val,
        time_frame  = time_val,
        lesson_type = lesson_type_raw,
        group_priv  = group_priv,
        price_pl    = price_val,
        client_id   = client_id,
        client      = client_name,
        horse       = horse,
        attendance  = attendance,
        payment     = payment,
    )

def get_current_employee():
    user_id = session.get('user_id')
    if not user_id:
        return None
    return Employee.query.filter_by(account_id=user_id).first()

def get_employee_role(employee):
    if not employee:
        return 'guest'

    if employee.role == 'admin':
        return 'admin'

    if employee.role == 'coordinator':
        return 'coordinator'

    return 'staff'


def handle_existing_client(data):
    client_id = data.get("existing_client_id")
    lessons   = data.get("lessons", [])

    if not client_id:
        return jsonify(success=False, error="No client selected")

    try:
        for l in lessons:
            # Camp + Voucher CR normalisation happens inside build_lesson_from_payload
            lesson = build_lesson_from_payload(l, client_id, client_name="")
            db.session.add(lesson)

        db.session.commit()
        return jsonify(success=True)

    except Exception as e:
        db.session.rollback()
        return jsonify(success=False, error=str(e))

def handle_new_client(data):
    name    = data.get("new_client_name")
    mobile  = data.get("mobile")
    lessons = data.get("lessons", [])

    if not name:
        return jsonify(success=False, error="Client name required")

    try:
        client = Client(
            full_name = name,
            mobile    = mobile,
            notes     = "",
        )
        db.session.add(client)
        db.session.flush()   # get client.client_id

        for l in lessons:
            # Camp + Voucher CR normalisation happens inside build_lesson_from_payload
            lesson = build_lesson_from_payload(l, client.client_id, client_name=name)
            db.session.add(lesson)

        db.session.commit()

        # Recalc after commit
        try:
            recalc_client_cascade(name)
        except Exception as e:
            print("Recalc failed:", e)

        return jsonify(success=True)

    except Exception as e:
        db.session.rollback()
        return jsonify(success=False, error=str(e))



def clean_name(s):
    if not s:
        return ""
    # Collapse multiple spaces, strip ends, title case
    return " ".join(s.strip().split()).title()

def clean_mobile(s):
    if not s:
        return ""
    return s.replace(" ", "").strip()

def compute_sort_order(day_of_week, timerange):
    # Day ordering for global weekly sort (Sunday → Saturday)
    day_index = {
        "Sunday": 1,
        "Monday": 2,
        "Tuesday": 3,
        "Wednesday": 4,
        "Thursday": 5,
        "Friday": 6,
        "Saturday": 7
    }.get(day_of_week, 99)

    # Extract start time from "HH:MM - HH:MM"
    try:
        start_time = timerange.split(" - ")[0]
        hours, minutes = map(int, start_time.split(":"))
        total_minutes = hours * 60 + minutes
    except:
        total_minutes = 9999  # fallback if bad data

    # Return a sortable integer
    # Example: Monday 07:00 → 1*10000 + 420 = 10420
    # We'll renumber these later to 1,2,3...
    return day_index * 10000 + total_minutes

def renumber_all_courses():
    courses = CourseReference.query.order_by(CourseReference.sort_order).all()
    counter = 1
    for c in courses:
        c.sort_order = counter
        counter += 1
    db.session.commit()

def get_active_term_weeks():
    term = Term.query.filter_by(active=True).first()
    if not term:
        return None

    weeks = []
    start = term.start_date
    for i in range(term.weeks):
        week_start = start + timedelta(days=i*7)
        week_end = week_start + timedelta(days=6)
        weeks.append((week_start, week_end))

    return weeks


def normalise_full_name(name: str) -> str:
    if not name:
        return ""

    import unicodedata
    import re

    # Strip accents
    name = unicodedata.normalize("NFKD", name)
    name = "".join(c for c in name if not unicodedata.combining(c))

    # Replace weird spaces
    name = name.replace("\xa0", " ")

    # Trim + collapse spaces
    name = " ".join(name.strip().split())

    # Split into parts (handles multi‑word names)
    parts = name.split()

    def fix_part(part):
        # Handle O', D', L', etc.
        if re.match(r"^[A-Za-z]'", part):
            return part[0].upper() + "'" + part[2:].capitalize()

        # Handle Mc / Mac prefixes
        if part.lower().startswith("mc") and len(part) > 2:
            return "Mc" + part[2:].capitalize()

        if part.lower().startswith("mac") and len(part) > 3:
            return "Mac" + part[3:].capitalize()

        # Handle hyphenated names (Smith-Jones)
        if "-" in part:
            return "-".join(p.capitalize() for p in part.split("-"))

        # Default proper case
        return part.capitalize()

    # Apply rules to each part
    cleaned = " ".join(fix_part(p) for p in parts)

    return cleaned

def levenshtein(a, b):
    # Simple pure‑Python Levenshtein distance
    if a == b:
        return 0
    if len(a) < len(b):
        return levenshtein(b, a)
    if len(b) == 0:
        return len(a)

    previous_row = range(len(b) + 1)
    for i, c1 in enumerate(a):
        current_row = [i + 1]
        for j, c2 in enumerate(b):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row

    return previous_row[-1]





# ------------------------------
# DISCLAIMER FORM FIELD MAP
# ------------------------------
HEIGHT_FIELDS = ["8", "14", "21", "28", "35", "39"]
WEIGHT_FIELDS = ["9", "15", "22", "29", "37", "38"]
NOTES_FIELDS  = ["11", "17", "25", "32", "60", "61"]

# ------------------------------
# INVITE FORM FIELD MAP
# ------------------------------
INVITE_FULLNAME_FIELDS = ["43", "46", "49", "52", "55", "58", "61", "64", "67", "70"]
INVITE_HEIGHT_FIELDS   = ["44", "47", "50", "53", "56", "59", "62", "65", "68", "71"]
INVITE_WEIGHT_FIELDS   = ["45", "48", "51", "54", "57", "60", "63", "66", "69", "72"]
INVITE_NOTES_FIELDS    = []   # none in this form



def send_sms_clicksend(to_number, message, sender_number):
    username = app.config['CLICKSEND_USERNAME']
    api_key  = app.config['CLICKSEND_API_KEY']

    auth = base64.b64encode(f"{username}:{api_key}".encode()).decode()

    payload = {
        "messages": [
            {
                "source": "python",
                "from": sender_number,
                "body": message,
                "to": to_number,
                "shorten_urls": False
            }
        ]
    }

    try:
        response = requests.post(
            "https://rest.clicksend.com/v3/sms/send",
            json=payload,
            headers={
                "Authorization": f"Basic {auth}",
                "Content-Type": "application/json"
            },
            timeout=10
        )

        print("ClickSend status code:", response.status_code)
        print("ClickSend REST response:", response.text)

        data = response.json()

        if data.get("response_code") == "SUCCESS":
            return True

        print("ClickSend returned non-success:", data)
        return False

    except Exception as e:
        print("ClickSend REST SMS failed:", e)
        return False




def create_app():
    app = Flask(__name__)
    app.config.from_object(Config)

    login_manager = LoginManager()
    login_manager.init_app(app)
    login_manager.login_view = "login"

    @login_manager.user_loader
    def load_user(user_id):
        return Account.query.get(int(user_id))

    # ⭐ ADD THIS RIGHT HERE
    db.init_app(app)
    Migrate(app, db)


    app.config["PROPAGATE_EXCEPTIONS"] = True
    app.config['SECRET_KEY'] = os.getenv("SECRET_KEY", "")
    app.config.from_object(Config())
    app.config['JOTFORM_API_KEY'] = os.getenv("JOTFORM_API_KEY", "")
    app.config['SMTP_HOST'] = os.getenv(
        "SMTP_HOST",
        ""
    )

    app.config['SMTP_USER'] = os.getenv(
        "SMTP_USER",
        ""
    )

    app.config['SMTP_PASS'] = os.getenv(
        "SMTP_PASS",
        ""
    )
    
    app.config['TURNSTILE_SITE_KEY'] = os.getenv(
        "TURNSTILE_SITE_KEY",
        ""
    )

    app.config['TURNSTILE_SECRET_KEY'] = os.getenv(
        "TURNSTILE_SECRET_KEY",
        ""
    )

    # ⭐ Allow uploads up to 20 MB
    app.config['MAX_CONTENT_LENGTH'] = 20 * 1024 * 1024

    # Load ClickSend credentials
    app.config['CLICKSEND_USERNAME'] = (
        os.environ.get('CLICKSEND_USERNAME')
        or os.environ.get('APPSETTING_CLICKSEND_USERNAME')
        or ""
    )

    app.config['CLICKSEND_API_KEY'] = (
        os.environ.get('CLICKSEND_API_KEY')
        or os.environ.get('APPSETTING_CLICKSEND_API_KEY')
        or ""
    )



    app.config['SQLALCHEMY_ECHO'] = False

    # print("IncomingSubmission columns:", IncomingSubmission.__table__.columns.keys())  # <-- remove or wrap
    
    

    # ⭐ NOW import + register wedding blueprints
    from weddings.routes.bookings import bookings_bp
    app.register_blueprint(bookings_bp)

    from weddings.routes.hub import hub_bp
    app.register_blueprint(hub_bp)

    from weddings.routes.staffing import staffing_bp
    app.register_blueprint(staffing_bp)

    from weddings.routes.job_master import job_master_bp
    app.register_blueprint(job_master_bp)

    from weddings.routes.job_instance import job_instance_bp
    app.register_blueprint(job_instance_bp)

    from weddings.routes.job_clone import job_clone_bp
    app.register_blueprint(job_clone_bp)

    from weddings.routes.wedding_list import wedding_list_bp
    app.register_blueprint(wedding_list_bp)

    from weddings.routes.public import public_bp
    app.register_blueprint(public_bp, url_prefix="/weddings")


    # ⭐ THEN import models
    from weddings.models.wedding import Wedding
    from weddings.models.staff_assignment import WeddingStaffAssignment
    from weddings.models.job_list_master import JobListMaster
    from weddings.models.job_list_instance import JobListInstance
    from weddings.models.caterer import Caterer
    from weddings.models.timeline import WeddingTimeline
    from weddings.models.detail_template import WeddingDetailLibrary

    # ---------------------------------------------------------
    # ⭐ GLOBAL ADMIN/MANAGEMENT PROTECTION FOR ALL NON-EMPLOYEE ROUTES
    # ---------------------------------------------------------
    @app.before_request
    def protect_admin_and_management():
        path = request.path

        print(f"PATH={path}")

        # Employee PIN login system stays separate
        if path.startswith("/employeehours"):
            return

        # Public root page
        if path == "/":
            return

        # Public wedding pages
        public_wedding_paths = [
            "/weddings/appointments",
            "/weddings/appointments-v2",
            "/weddings/viewing-pack",
            "/weddings/terms-and-conditions",
        ]

        if any(path.startswith(p) for p in public_wedding_paths):
            return

        # ⭐ Allow login + static files (endpoint is unreliable here)
        if path.startswith("/login") or path.startswith("/static"):
            return

        # ⭐ Maintenance users
        if current_user.is_authenticated and current_user.role == "maintenance":
            if (
                path.startswith("/maintenance")
                or path.startswith("/upload_receipt")
                or path.startswith("/upload_receipt_file")
                or path.startswith("/receipt_recall")
            ):
                return

            abort(403)

        # ⭐ Coordinator users
        if current_user.is_authenticated and current_user.role == "coordinator":
            if (
                path.startswith("/coordinator")
            ):
                return

            abort(403)

        # ⭐ Wait Staff users
        if current_user.is_authenticated and current_user.role == "waitstaff":
            if (
                path.startswith("/waitstaff")
            ):
                return

            abort(403)

        # ⭐ Caterer users
        if current_user.is_authenticated and current_user.role == "caterer":
            if (
                path.startswith("/caterer")
            ):
                return

            abort(403)

        # ⭐ Decorator users
        if current_user.is_authenticated and current_user.role == "decorator":
            if (
                path.startswith("/decorator")
            ):
                return

            abort(403)


        # Everything else requires admin/management login
        if not current_user.is_authenticated:
            return redirect(url_for("login"))

        if current_user.role not in ["admin", "management"]:
            abort(403)

    from werkzeug.security import generate_password_hash, check_password_hash

    @app.route("/admin/users")
    def admin_users():
        users = Account.query \
            .filter(Account.role != "staff") \
            .order_by(Account.username.asc()) \
            .all()
        return render_template("admin_users.html", users=users)

    @app.route("/admin/users/add", methods=["GET", "POST"])
    def admin_users_add():
        if request.method == "POST":
            username = request.form.get("username").strip()
            full_name = request.form.get("full_name").strip()
            role = request.form.get("role").strip()
            password = request.form.get("password").strip()

            if not username or not full_name or not role or not password:
                flash("All fields required.", "danger")
                return redirect(url_for("admin_users_add"))

            hashed = generate_password_hash(password)

            u = Account(
                username=username,
                full_name=full_name,
                role=role,
                password_hash=hashed,
                active=True
            )

            db.session.add(u)
            db.session.commit()

            flash("User created.", "success")
            return redirect(url_for("admin_users"))

        return render_template("admin_users_add.html")


    @app.route("/admin/users/<int:user_id>/edit", methods=["GET", "POST"])
    def admin_users_edit(user_id):
        u = Account.query.get_or_404(user_id)

        if request.method == "POST":
            u.username = request.form.get("username").strip()
            u.full_name = request.form.get("full_name").strip()
            u.role = request.form.get("role").strip()
            u.active = True if request.form.get("active") == "on" else False

            db.session.commit()
            flash("User updated.", "success")
            return redirect(url_for("admin_users"))

        return render_template("admin_users_edit.html", user=u)


    @app.route("/admin/users/<int:user_id>/reset_password", methods=["POST"])
    def admin_users_reset_password(user_id):
        u = Account.query.get_or_404(user_id)

        new_pass = request.form.get("new_password")
        if not new_pass:
            flash("Password required.", "danger")
            return redirect(url_for("admin_users"))

        u.password_hash = generate_password_hash(new_pass)
        db.session.commit()

        flash("Password reset.", "success")
        return redirect(url_for("admin_users"))


    @app.route("/admin/users/<int:user_id>/deactivate", methods=["POST"])
    def admin_users_deactivate(user_id):
        u = Account.query.get_or_404(user_id)
        u.active = False
        db.session.commit()

        flash("User deactivated.", "info")
        return redirect(url_for("admin_users"))


    @app.route("/admin/users/<int:user_id>/activate", methods=["POST"])
    def admin_users_activate(user_id):
        u = Account.query.get_or_404(user_id)
        u.active = True
        db.session.commit()

        flash("User activated.", "success")
        return redirect(url_for("admin_users"))




    @app.route("/fetch_gift_vouchers")
    def fetch_gift_vouchers():
        print("FETCH GV ROUTE HIT — BEFORE API KEY CHECK")
        import requests
        from datetime import datetime
        from models import GiftVoucherSubmission
        from helpers_jf import GIFT_VOUCHER_FORM_ID, parse_gift_voucher_payload

        api_key = current_app.config.get("JOTFORM_API_KEY")
        if not api_key:
            flash("Missing JotForm API key", "danger")
            return redirect(url_for("gift_vouchers"))

        # BUILD URL FIRST
        url = f"https://api.jotform.com/form/{GIFT_VOUCHER_FORM_ID}/submissions?apiKey={api_key}"

        # DEBUG PRINT
        print("DEBUG FETCH URL:", url)


        response = requests.get(url)
        print("RAW RESPONSE:", response.text)
        data = response.json()

        if data.get("responseCode") != 200:
            flash("Failed to fetch from JotForm", "danger")
            return redirect(url_for("gift_vouchers"))

        submissions = data.get("content", [])
        new_count = 0

        for sub in submissions:
            submission_id = sub.get("id")
            created_at = sub.get("created_at")

            # Skip duplicates
            existing = GiftVoucherSubmission.query.filter_by(submission_id=submission_id).first()
            if existing:
                continue

            parsed = parse_gift_voucher_payload(sub)

            entry = GiftVoucherSubmission(
                submission_id=submission_id,
                created_at=datetime.strptime(created_at, "%Y-%m-%d %H:%M:%S"),

                purchaser_name=parsed["purchaser_name"],
                recipient_name=parsed["recipient_name"],
                voucher_number=parsed["voucher_number"],
                amount_payable=parsed["amount_payable"],

                ignored=False,
                processed=False
            )

            db.session.add(entry)
            new_count += 1

        db.session.commit()

        flash(f"Imported {new_count} new gift vouchers.", "success")
        return redirect(url_for("gift_vouchers"))

    # ---------------------------------------------------------
    # HELPERS (ALL INSIDE create_app)
    # ---------------------------------------------------------



    def load_wedding_unsubscribes():
        base = os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(base, "unsubscribe", "wedding_unsubscribe.txt")

        if not os.path.exists(path):
            return set()

        with open(path, "r") as f:
            return {line.strip() for line in f if line.strip()}

    def generate_invite_token(lesson_date_str, lesson_time_str):
        """
        Generates a unique invite token. If a collision occurs,
        regenerates a new random suffix until unique.
        """
        import secrets
        import string

        date_comp = (lesson_date_str or "").replace("-", "")
        time_comp = (lesson_time_str or "").replace(":", "")[:4]

        while True:
            rand = ''.join(secrets.choice(string.ascii_uppercase + string.digits) for _ in range(6))
            token = f"TR-{date_comp}-{time_comp}-{rand}"

            # Check DB for existing token
            exists = db.session.query(
                db.session.query(LessonInvite.id).filter_by(invite_token=token).exists()
            ).scalar()

            if not exists:
                return token
            # else: collision → loop again

    def teacher_times_map():
        rows = get_static_teacher_time()   # <— cached rows instead of DB query

        out = {}
        for r in rows:
            teacher_key = r.teacher_key
            weekday = str(r.weekday)
            time_val = r.time

            if teacher_key not in out:
                out[teacher_key] = {}
            if weekday not in out[teacher_key]:
                out[teacher_key][weekday] = []

            out[teacher_key][weekday].append(time_val)

        return out

    def match_submission_to_invite(sub):
        payload = json.loads(sub.raw_payload)
        riders = parse_jotform_payload(payload, forced_submission_id=sub.id)
        if not riders:
            return None

        token = (
            riders[0].get("invite_token") or
            riders[0].get("i_t") or
            riders[0].get("token")
        )

        if not token:
            return None

        invite = db.session.query(LessonInvite).filter(
                LessonInvite.token == token,
                LessonInvite.status != "completed"
        ).first()

        return invite

    def get_or_create_client_from_rider(rider, invite_mobile, submission_id):
        name = normalise_full_name(rider["name"])

        # Match by NAME ONLY
        client = db.session.query(Client).filter(
            func.lower(Client.full_name) == name.lower()
        ).first()

        if client:
            return client

        # Create new client
        client = Client(
            full_name=name,
            mobile=invite_mobile or "",
            email_primary=rider.get("email") or "",
            guardian_name=rider.get("guardian") or "",
            jotform_submission_id=submission_id
        )

        db.session.add(client)
        return client


    def create_lesson_from_invite(invite, primary_client):
        clean_time = invite.time_frame
        start, end = clean_time.split(" - ")

        lesson = Lesson(
            client_id=primary_client.client_id,
            lesson_date=invite.lesson_date,
            start_time=start,
            end_time=end,
            lesson_type=invite.lesson_type,
            group_priv=invite.group_priv,
            attendance="Pending",
            payment=None
        )

        db.session.add(lesson)
        db.session.commit()
        return lesson

    def attach_rider_to_lesson(lesson, invite, client, rider):
        # Attach rider-specific notes to the existing lesson
        note = rider.get("notes")
        if note:
            existing = lesson.notes or ""
            lesson.notes = existing + f"\n{client.full_name}: {note}"


    # Utilities
    def normalize_name_for_lookup(name):
        return re.sub(r'[^a-z]', '', (name or '').lower())

    def norm(s):
        return re.sub(r'\s+', '', (s or '').strip().lower())

    def norm_timerange_key(timerange):
        return re.sub(r'[\s:-]+', '', (timerange or '').strip())

    def to_proper_case(s):
        return ' '.join(word.capitalize() for word in (s or '').split())

    def parse_money(v):
        if v is None:
            return None
        s = str(v).strip()
        if s == '':
            return None
        s = re.sub(r'[\$,]', '', s)
        try:
            return float(s)
        except Exception:
            return None

    def parse_selected_date():
        raw = request.values.get('date') or request.values.get('selected_date') or ''
        try:
            return datetime.strptime(raw, '%Y-%m-%d').date(), raw
        except Exception:
            return None, raw

    # Register helpers with Jinja
    app.jinja_env.globals.update(
        parse_money=parse_money,
        to_proper_case=to_proper_case,
        norm=norm,
        norm_timerange_key=norm_timerange_key,
        normalize_name_for_lookup=normalize_name_for_lookup
    )

    def finalize_invite_and_submission(invite, sub, lesson):
        invite.lesson_id = lesson.lesson_id
        invite.status = "completed"
        sub.processed = True
        db.session.commit()


    @app.route("/generate_lessons", methods=["POST"])
    def generate_lessons():
        data = request.get_json()
        course_code = data.get("course_code")
        ids = data.get("ids", [])

        if not ids:
            return jsonify(success=False, error="No rider IDs provided")

        course = CourseReference.query.filter_by(course_code=course_code).first()
        if not course:
            return jsonify(success=False, error="Course not found")

        term = get_active_term()
        if not term:
            return jsonify(success=False, error="No active term set")

        # Build term weeks (each week_start is always a Sunday)
        week_starts = build_term_weeks(term)

        # Get all approved riders for pricing logic
        approved = CourseFormSubmission.query.filter_by(
            status="approved",
            current_course=course_code,
            term_year=term.year,
            term_number=term.term_number
        ).all()

        # Weekday mapping (same as PDF generator)
        weekday_map = {
            "Monday": 0,
            "Tuesday": 1,
            "Wednesday": 2,
            "Thursday": 3,
            "Friday": 4,
            "Saturday": 5,
            "Sunday": 6
        }

        course_weekday = weekday_map.get(course.day_of_week, 0)

        created = 0

        for rid in ids:
            r = CourseFormSubmission.query.get(rid)
            if not r:
                continue

            if r.frequency not in ("W", "F"):
                continue

            # ⭐ Convert "W6" → 6 (default W1)
            if r.start_week and r.start_week.startswith("W"):
                start_week = int(r.start_week[1:])
            else:
                start_week = 1

            # PRICE SELECTION
            if r.price_override is not None:
                price = r.price_override
            elif r.price is not None:
                price = r.price
            else:
                price = calculate_price(
                    group_priv=course.group_priv,
                    ftor=r.ftor,
                    frequency=r.frequency,
                    rider_name=r.rider_name,
                    approved_submissions=approved
                )
                if price is None:
                    continue

            price = float(price)

            # ⭐ NEW WEEK INDEX LOGIC (W1 → W10)
            week_indexes = []

            if r.frequency == "W":
                # Weekly: start_week → 10
                for w in range(start_week, 11):
                    week_indexes.append(w - 1)

            else:
                # Fortnightly: start_week, start_week+2, ... → 10
                w = start_week
                while w <= 10:
                    week_indexes.append(w - 1)
                    w += 2

            lesson_no = 1

            for wi in week_indexes:
                week_start = week_starts[wi]          # Always a Sunday
                week_start_weekday = week_start.weekday()  # Should be 6

                # Align to correct course day (same logic as PDF)
                offset_days = (course_weekday - week_start_weekday) % 7
                lesson_date = week_start + timedelta(days=offset_days)

                # Create lesson
                lesson = Lesson(
                    lesson_date=lesson_date,
                    time_frame=course.timerange,
                    block_key="",
                    course_code=course_code,
                    client=r.rider_name,
                    horse=r.horse_1,
                    adjust=0,
                    carry_fwd=None,
                    payment=None,
                    price_pl=price,
                    attendance=None,
                    balance=None,
                    lesson_notes="",
                    lesson_type="Arena",
                    group_priv=course.group_priv,
                    blockends=None,
                    lesson_no=str(lesson_no),
                    freq=r.frequency,
                    voucher_number=None
                )

                db.session.add(lesson)
                lesson_no += 1
                created += 1

        db.session.commit()
        return jsonify(success=True, created=created)


    @app.route("/health")
    def health():
        return "OK", 200


    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            username = request.form.get("user", "").strip()
            password = request.form.get("password", "").strip()

            user = Account.query.filter_by(username=username, active=True).first()
            if user and check_password_hash(user.password_hash, password):

                # --- OLD SYSTEM (keeps current users working) ---
                session["user_id"] = user.id
                session["username"] = user.username

                # --- NEW SYSTEM (Flask-Login) ---
                login_user(user)

                if user.role == "maintenance":
                    return redirect(url_for("maintenance_dashboard"))

                if user.role == "coordinator":
                    return redirect(url_for("coordinator_dashboard"))

                if user.role == "waitstaff":
                    return redirect(url_for("waitstaff_dashboard"))

                if user.role == "caterer":
                    return redirect(url_for("caterer_dashboard"))

                if user.role == "decorator":
                    return redirect(url_for("decorator_dashboard"))

                return redirect(url_for("dashboard"))
            return render_template("login.html", error="Invalid username or password")

        return render_template("login.html")


    @app.route("/decorator")
    @login_required
    def decorator_dashboard():

        allowed_roles = ["admin", "management", "decorator"]

        if current_user.role not in allowed_roles:
            abort(403)

        return render_template("weddings/decorator_dashboard.html")

    @app.route("/caterer")
    @login_required
    def caterer_dashboard():

        allowed_roles = ["admin", "management", "caterer"]

        if current_user.role not in allowed_roles:
            abort(403)

        return render_template("weddings/caterer_dashboard.html")

    @app.route("/waitstaff")
    @login_required
    def waitstaff_dashboard():

        allowed_roles = ["admin", "management", "waitstaff"]

        if current_user.role not in allowed_roles:
            abort(403)

        return render_template("weddings/waitstaff_dashboard.html")

    @app.route("/maintenance")
    @login_required
    def maintenance_dashboard():

        allowed_roles = ["admin", "management", "maintenance"]

        if current_user.role not in allowed_roles:
            abort(403)

        return render_template("maintenance_dashboard.html")

    @app.route("/coordinator")
    @login_required
    def coordinator_dashboard():

        allowed_roles = ["admin", "management", "coordinator"]

        if current_user.role not in allowed_roles:
            abort(403)

        return render_template("weddings/coordinator_dashboard.html")

    @app.route("/equestrian-dashboard")
    @login_required
    def equestrian_dashboard():
        return render_template("equestrian_dashboard.html")

    @app.route("/wedding-dashboard-menu")
    @login_required
    def wedding_dashboard_menu():
        return render_template("Wedding_dashboard_menu.html")

    @app.route("/admin-dashboard")
    @login_required
    def admin_dashboard():
        return render_template("admin_dashboard.html")

    @app.route("/user_dashboards")
    @login_required
    def user_dashboards():

        if current_user.role not in ["admin", "management"]:
            abort(403)

        return render_template("user_dashboards.html")

    @app.route("/caterer_weddings")
    @login_required
    def caterer_weddings():

        allowed_roles = ["admin", "management", "caterer"]

        if current_user.role not in allowed_roles:
            abort(403)

        weddings = Wedding.query.filter(
            Wedding.booking_status == "approved",
            or_(
                Wedding.event_type == "Ceremony & Reception",
                Wedding.event_type == "Garden Hire & Reception"
            ),
            func.upper(Wedding.service).notin_(["IND", "SP"])
        ).order_by(
            Wedding.wedding_date.asc()
        ).all()

        return render_template(
            "weddings/ousby_weddings.html",
            weddings=weddings
        )

    @app.route("/superlookup", methods=["GET", "POST"])
    def superlookup():
        print(">>> SUPERLOOKUP ROUTE HIT")
        q = request.form.get("q", "").strip()
        results = []

        if q:
            q_lower = q.lower()
            matches = Client.query.filter(
                db.or_(
                    func.coalesce(Client.full_name, '').ilike(f"%{q_lower}%"),
                    func.coalesce(Client.guardian_name, '').ilike(f"%{q_lower}%"),
                    func.coalesce(Client.email_primary, '').ilike(f"%{q_lower}%"),
                    func.coalesce(Client.mobile, '').ilike(f"%{q_lower}%")
                )
            ).all()

            for c in matches:
                print("RAW:", c.full_name)
                print("HIGHLIGHTED:", highlight(c.full_name, q))

                results.append({
                    "name": highlight(c.full_name, q),
                    "mobile": highlight(c.mobile, q),
                    "guardian": highlight(c.guardian_name, q),
                    "email": highlight(c.email_primary, q)
                })

        return render_template("superlookup.html", q=q, results=results)

    @app.route("/logout")
    def logout():
        session.clear()
        return redirect(url_for("login"))

    @app.route("/admin_reset_password/<username>/<newpassword>")
    def admin_reset_password(username, newpassword):
        user = Users.query.filter_by(username=username).first()
        if not user:
            return f"User '{username}' does not exist"

        user.password_hash = generate_password_hash(newpassword)
        db.session.commit()
        return f"Password for '{username}' reset successfully"



    @app.route("/admin_create_user/<username>/<password>/<role>")
    @login_required
    @role_required("admin", "management")
    def admin_create_user(username, password, role):
        existing = Users.query.filter_by(username=username).first()
        if existing:
            return f"User '{username}' already exists"

        pw_hash = generate_password_hash(password)
        user = Users(username=username, password_hash=pw_hash, active=True, role=role)
        db.session.add(user)
        db.session.commit()

        return f"User '{username}' created with role '{role}'"

    @app.route("/delete_receipt", methods=["POST"])
    @login_required
    def delete_receipt():
        data = request.get_json()
        receipt_id = data.get("id")

        r = Receipt.query.get(receipt_id)
        if not r:
            return {"status": "error", "message": "Receipt not found"}, 404

        file_path = os.path.join("static", r.image_path)
        if os.path.exists(file_path):
            os.remove(file_path)

        db.session.delete(r)
        db.session.commit()

        return {"status": "success"}

    @app.route("/set_receipt_notes", methods=["POST"])
    @login_required
    def set_receipt_notes():
        receipt_id = request.form.get("receipt_id")
        notes = request.form.get("notes")

        receipt = Receipt.query.get(receipt_id)

        if receipt:
            receipt.notes = notes
            db.session.commit()

        return "OK"

    @app.route("/receipt_recall_txt")
    @login_required
    def receipt_recall_txt():

        fy = request.args.get("fy")
        category = request.args.get("category")
        subfolder = request.args.get("subfolder")
        account = request.args.get("account")
        company = request.args.get("company")
        date_from = request.args.get("date_from")
        date_to = request.args.get("date_to")
        notes = request.args.get("notes")

        q = Receipt.query.filter(
            Receipt.reviewed == True,
            Receipt.fy.isnot(None),
            Receipt.fy != "",
            Receipt.paid_date.isnot(None)
        )

        if fy:
            q = q.filter(Receipt.fy == fy)

        if category:
            q = q.filter(Receipt.category == category)

        if subfolder:
            q = q.filter(Receipt.subfolder == subfolder)

        if account:
            q = q.filter(Receipt.account == account)

        if company:
            q = q.filter(
                Receipt.company.ilike(
                    f"%{company}%"
                )
            )

        if notes:
            q = q.filter(
                Receipt.notes.ilike(f"%{notes}%")
            )

        if date_from:
            q = q.filter(
                Receipt.paid_date >= datetime.strptime(
                    date_from,
                    "%Y-%m-%d"
                ).date()
            )

        if date_to:
            q = q.filter(
                Receipt.paid_date <= datetime.strptime(
                    date_to,
                    "%Y-%m-%d"
                ).date()
            )

        receipts = q.order_by(
            Receipt.paid_date.asc()
        ).all()

        lines = []

        lines.append("CHERBON RECEIPT REPORT")
        lines.append("")

        if fy:
            lines.append(f"FY: {fy}")

        if category:
            lines.append(f"Category: {category}")

        if subfolder:
            lines.append(f"Subfolder: {subfolder}")

        if account:
            lines.append(f"Account: {account}")

        if company:
            lines.append(f"Supplier: {company}")

        if notes:
            lines.append(f"Notes Search: {notes}")

        if date_from or date_to:
            lines.append(
                f"Date Range: {date_from or 'Start'} to {date_to or 'End'}"
            )

        lines.append("")
        lines.append(
            f"{'PAID DATE':<12} "
            f"{'COMPANY':<30} "
            f"{'NOTES':<25} "
            f"{'INV#':<15} "            
            f"{'GST':>12} "
            f"{'TOTAL':>12} "
            f"{'ACCOUNT':<25}"
        )

        lines.append("-" * 132)

        total_value = 0

        for r in receipts:

            try:
                amount = float(r.total or 0)
            except:
                amount = 0

            total_value += amount

            paid_date = (
                r.paid_date.strftime("%d/%m/%Y")
                if r.paid_date
                else ""
            )

            company_name = (r.company or "")[:35]

            account_name = (r.account or "")[:25]

            notes = (r.notes or "")[:25]

            invoice_number = (
                r.invoice_number or ""
            )[:15]

            try:
                gst = float(r.gst or 0)
            except:
                gst = 0

            lines.append(
                f"{paid_date:<12} "
                f"{company_name:<30} "
                f"{notes:<25} "
                f"{invoice_number:<15} "                
                f"{gst:>12.2f} "
                f"{amount:>12.2f} "
                f"{account_name:<25}"
            )

        lines.append("")
        lines.append("-" * 118)
        lines.append(f"Records: {len(receipts)}")
        lines.append(f"Total: ${total_value:,.2f}")

        txt_content = "\n".join(lines)

        return Response(
            txt_content,
            mimetype="text/plain",
            headers={
                "Content-Disposition":
                "attachment; filename=receipt_report.txt"
            }
        )


    @app.route(
        "/receipt_delete/<int:receipt_id>",
        methods=["POST"]
    )
    @login_required
    def receipt_delete(receipt_id):

        receipt = Receipt.query.get_or_404(
            receipt_id
        )

        db.session.delete(receipt)

        db.session.commit()

        flash(
            "Receipt deleted.",
            "success"
        )

        return redirect(
            url_for("receipt_recall")
        )

    @app.route(
        "/receipt_edit/<int:receipt_id>",
        methods=["GET", "POST"]
    )
    @login_required
    def receipt_edit(receipt_id):

        receipt = Receipt.query.get_or_404(
            receipt_id
        )

        if request.method == "POST":

            receipt.company = request.form.get(
                "company"
            )

            receipt.account = request.form.get(
                "account"
            )

            receipt.category = request.form.get(
                "category"
            )

            receipt.subfolder = request.form.get(
                "subfolder"
            )

            receipt.notes = request.form.get(
                "notes"
            )

            receipt.invoice_number = request.form.get(
                "invoice_number"
            )

            receipt.subtotal = request.form.get(
                "subtotal"
            )

            receipt.gst = request.form.get(
                "gst"
            )

            receipt.total = request.form.get(
                "total"
            )

            db.session.commit()

            flash(
                "Receipt updated.",
                "success"
            )

            return redirect(
                url_for("receipt_recall")
            )

        return render_template(
            "receipt_edit.html",
            receipt=receipt
        )

    @app.route("/set_receipt_account", methods=["POST"])
    @login_required
    def set_receipt_account():
        data = request.get_json()
        r = Receipt.query.get(data["id"])

        if not r:
            return {"status": "error"}, 404

        r.account = data["account"]
        db.session.commit()

        return {"status": "success"}


    @app.route("/set_company/<int:receipt_id>", methods=["POST"])
    def set_company(receipt_id):
        data = request.get_json()
        company = data.get("company", "")

        receipt = Receipt.query.get(receipt_id)
        if receipt:
            receipt.company = company
            db.session.commit()

        return "OK", 200


    @app.route("/set_receipt_total", methods=["POST"])
    def set_receipt_total():
        data = request.get_json()
        r = Receipt.query.get(data["id"])
        r.total = data["total"]
        db.session.commit()
        return "OK"

    @app.route("/set_receipt_gst", methods=["POST"])
    def set_receipt_gst():
        data = request.get_json()
        r = Receipt.query.get(data["id"])
        r.gst = data["gst"]
        db.session.commit()
        return "OK"

    @app.route("/set_receipt_subtotal", methods=["POST"])
    def set_receipt_subtotal():
        data = request.get_json()
        r = Receipt.query.get(data["id"])
        r.subtotal = data["subtotal"]
        db.session.commit()
        return "OK"

    @app.route("/set_receipt_invoice_number", methods=["POST"])
    def set_receipt_invoice_number():
        data = request.get_json()
        r = Receipt.query.get(data["id"])
        r.invoice_number = data["invoice_number"]
        db.session.commit()
        return "OK"

    @app.route("/set_receipt_abn", methods=["POST"])
    def set_receipt_abn():
        data = request.get_json()
        r = Receipt.query.get(data["id"])
        r.abn = data["abn"]
        db.session.commit()
        return "OK"


    @app.route("/receipts_home")
    @login_required
    def receipts_home():
        return render_template("receipts_home.html")


    @app.route("/set_receipt_category", methods=["POST"])
    @login_required
    def set_receipt_category():
        data = request.get_json()
        r = Receipt.query.get(data["id"])

        if not r:
            return {"status": "error", "msg": "Not found"}, 404

        old_path = os.path.join("static", r.image_path)
        r.category = data["category"]

        # Move file only if subfolder already chosen
        if r.subfolder:
            new_dir = os.path.join("static", "receipts", r.category, r.subfolder)
            os.makedirs(new_dir, exist_ok=True)

            new_path = os.path.join(new_dir, os.path.basename(r.image_path))
            shutil.move(old_path, new_path)

            r.image_path = os.path.relpath(new_path, "static")

        db.session.commit()
        return {"status": "success", "category": r.category}

    @app.route("/set_receipt_subfolder", methods=["POST"])
    @login_required
    def set_receipt_subfolder():
        data = request.get_json()
        r = Receipt.query.get(data["id"])

        if not r:
            return {"status": "error"}, 404

        old_path = os.path.join("static", r.image_path)

        # Correct key name from JS
        r.subfolder = data["subfolder"]

        # Build new directory
        new_dir = os.path.join("static", "receipts", r.category, r.subfolder)
        os.makedirs(new_dir, exist_ok=True)

        # Move file
        new_path = os.path.join(new_dir, os.path.basename(r.image_path))
        if os.path.exists(old_path):
            shutil.move(old_path, new_path)
        else:
            flash(f"File not found: {old_path}", "danger")
            return redirect(url_for("receipt_review"))

        # Update DB path
        r.image_path = os.path.relpath(new_path, "static")

        db.session.commit()
        return {"status": "success"}

    @app.route("/receipt_recall", methods=["GET"])
    @login_required
    def receipt_recall():
        # Get filters from query string
        fy = request.args.get("fy")
        category = request.args.get("category")
        subfolder = request.args.get("subfolder")
        account = request.args.get("account")
        company = request.args.get("company")
        notes = request.args.get("notes")

        # Base query: only show receipts that are fully processed
        q = Receipt.query.filter(
            Receipt.reviewed == True,
            Receipt.fy.isnot(None),
            Receipt.fy != "",
            Receipt.category.isnot(None),
            Receipt.category != "",
            Receipt.subfolder.isnot(None),
            Receipt.subfolder != "",
            Receipt.paid_date.isnot(None)
        )

        # Apply filters
        if fy:
            q = q.filter(Receipt.fy == fy)

        if category:
            q = q.filter(Receipt.category == category)

        if subfolder:
            q = q.filter(Receipt.subfolder == subfolder)

        if account:
            q = q.filter(Receipt.account == account)

        if company:
            q = q.filter(
                Receipt.company.ilike(f"%{company}%")
            )

        if notes:
            q = q.filter(
                Receipt.notes.ilike(f"%{notes}%")
            )
     
        # Order by PAID DATE (correct for accounting)
        receipts = q.order_by(Receipt.paid_date.desc()).all()

        # Build FY list dynamically
        fy_list = sorted({
            r.fy for r in Receipt.query.filter(
                Receipt.fy.isnot(None),
                Receipt.fy != ""
            ).all()
        })

        # Build dynamic subfolder list from filesystem
        BASE = "static/receipts"
        SUBFOLDERS = {
            "weddings": sorted(os.listdir(os.path.join(BASE, "weddings"))),
            "equestrian": sorted(os.listdir(os.path.join(BASE, "equestrian")))
        }

        # Build dynamic account list
        account_list = sorted({
            r.account for r in Receipt.query.filter(
                Receipt.account.isnot(None),
                Receipt.account != ""
            ).all()
        })

        return render_template(
            "receipt_recall.html",
            receipts=receipts,
            fy_list=fy_list,
            subfolders=SUBFOLDERS,
            account_list=account_list,
            selected_fy=fy,
            selected_category=category,
            selected_subfolder=subfolder,
            selected_account=account,
            selected_company=company,
            selected_notes=notes,
        )

    @app.route("/set_receipt_invoice_date", methods=["POST"])
    @login_required
    def set_receipt_invoice_date():
        data = request.get_json()
        r = Receipt.query.get(data["id"])

        if not r:
            return {"status": "error", "msg": "Not found"}, 404

        r.invoice_date = parse_any_date(data["invoice_date"])
        db.session.commit()

        return {"status": "success"}


    @app.route("/set_receipt_paid_date", methods=["POST"])
    @login_required
    def set_receipt_paid_date():
        data = request.get_json()
        r = Receipt.query.get(data["id"])

        if not r:
            return {"status": "error", "msg": "Not found"}, 404

        paid = parse_any_date(data["paid_date"])
        r.paid_date = paid

        # Auto‑calculate FY from paid date
        r.fy = calculate_fy_from_paid(paid)

        db.session.commit()

        return {"status": "success", "fy": r.fy}


    @app.route("/mark_receipt_reviewed", methods=["POST"])
    @login_required
    def mark_receipt_reviewed():
        data = request.get_json()
        r = Receipt.query.get(data["id"])

        if not r:
            return {"status": "error", "msg": "Not found"}, 404

        r.reviewed = data["reviewed"]
        db.session.commit()

        return {"status": "success"}


    @app.route("/upload_receipt", methods=["GET", "POST"])
    def upload_receipt():

        allowed_roles = ["admin", "management", "maintenance"]

        if current_user.role not in allowed_roles:
            return "Access denied", 403

        if request.method == "POST":
            print("***** PHOTO ROUTE HIT *****")

            file = request.files.get("photo")
            notes = request.form.get("notes", "")

            if not file:
                return "No file", 400

            filename = secure_filename(file.filename)

            save_path = os.path.join(
                "static/receipts/raw",
                filename
            )

            file.save(save_path)

            text = extract_text(save_path)

            vendor = identify_vendor(text)

            if vendor:
                print(f"VENDOR FOUND: {vendor.name}")
            else:
                print("VENDOR NOT FOUND")

            parsed = parse_by_vendor(vendor, text)

            print("PARSED DATA:", parsed)

            paid = parse_any_date(
                parsed.get("paid_date")
            )

            receipt = Receipt(
                staff_id=current_user.id,
                image_path=f"receipts/raw/{filename}",

                account=parsed.get("account"),

                notes=parsed.get("notes", notes),
                category=parsed.get("category"),
                subfolder=parsed.get("subfolder"),

                company=parsed.get("company"),
                invoice_number=parsed.get("invoice_number"),
                abn=parsed.get("abn"),

                total=parsed.get("total"),
                gst=parsed.get("gst"),
                

                invoice_date=parse_any_date(
                    parsed.get("date")
                ),
                paid_date=paid,
                fy=calculate_fy(paid)
                if paid else None
            )

            db.session.add(receipt)
            db.session.commit()

            flash(
                "Receipt uploaded and OCR processed.",
                "success"
            )

            return redirect(
                url_for("receipt_review")
            )

        return render_template(
            "upload_receipt.html"
        )

    @app.route("/upload_receipt_file", methods=["GET", "POST"])
    def upload_receipt_file():

        allowed_roles = ["admin", "management", "maintenance"]
        if current_user.role not in allowed_roles:
            return "Access denied", 403

        if request.method == "POST":
            file = request.files.get("file")
            notes = request.form.get("notes", "")

            if not file:
                return "No file", 400

            filename = secure_filename(file.filename)
            save_path = os.path.join("static/receipts/raw", filename)
            file.save(save_path)

            text = extract_text(save_path)
            print("===== OCR TEXT START =====")
            print(text)
            print("===== OCR TEXT END =====")
            
            vendor = identify_vendor(text)

            if vendor:
                print(f"VENDOR FOUND: {vendor.name}")
            else:
                print("VENDOR NOT FOUND")

            parsed = parse_by_vendor(vendor, text)

            print("PARSED DATA:", parsed)

            paid = parse_any_date(parsed.get("paid_date"))

            r = Receipt(
                staff_id=current_user.id,
                image_path=f"receipts/raw/{filename}",
                
                account=parsed.get("account"),

                notes=parsed.get("notes", notes),
                category=parsed.get("category"),
                subfolder=parsed.get("subfolder"),

                company=parsed.get("company"),
                invoice_number=parsed.get("invoice_number"),
                abn=parsed.get("abn"),

                total=parsed.get("total"),
                gst=parsed.get("gst"),
                

                invoice_date=parse_any_date(parsed.get("date")),
                paid_date=paid,
                fy=calculate_fy(paid) if paid else None
            )

            db.session.add(r)
            db.session.commit()

            flash("File uploaded and OCR processed.", "success")
            return redirect(url_for("receipt_review"))

        return render_template("upload_receipt_file.html")




    @app.route("/receipt_review")
    @login_required
    def receipt_review():
        receipts = Receipt.query.filter(
            (Receipt.reviewed == False) |
            (Receipt.category == None) |
            (Receipt.subfolder == None) |
            (Receipt.paid_date == None)
        ).order_by(Receipt.created_at.desc()).all()

        # Nothing left to review
        if not receipts:
            flash("All receipts reviewed.", "success")
            return redirect(url_for("upload_receipt_file"))

        bris = pytz.timezone("Australia/Brisbane")

        for r in receipts:
            if r.created_at:
                r.local_created = r.created_at.astimezone(bris)

        BASE = "static/receipts"

        SUBFOLDERS = {
            "weddings": sorted(os.listdir(os.path.join(BASE, "weddings"))),
            "equestrian": sorted(os.listdir(os.path.join(BASE, "equestrian")))
        }

        return render_template(
            "receipt_review.html",
            receipts=receipts,
            subfolders=SUBFOLDERS
        )

    @app.route("/gift_voucher_edit/<int:id>", methods=["GET", "POST"])
    def gift_voucher_edit(id):
        from models import GiftVoucherSubmission
        from datetime import datetime

        v = GiftVoucherSubmission.query.get_or_404(id)

        if request.method == "POST":
            # Clean purchaser + recipient names
            purchaser = smart_proper_name(request.form.get("purchaser_name", v.purchaser_name))
            recipient = smart_proper_name(request.form.get("recipient_name", v.recipient_name))

            # Clean voucher number (trim only)
            voucher_no = request.form.get("voucher_number", v.voucher_number).strip()

            # Clean amount (trim only)
            amount = request.form.get("amount_payable", v.amount_payable).strip()

            # Save cleaned values
            v.purchaser_name = purchaser
            v.recipient_name = recipient
            v.voucher_number = voucher_no
            v.amount_payable = amount

            db.session.commit()
            flash("Voucher updated successfully.", "success")
            return redirect(url_for("gift_vouchers"))

        return render_template("gift_voucher_edit.html", v=v)

    @app.route('/pull_courses_from_jotform')
    def pull_courses_from_jotform():
        import requests
        import datetime
        import json
        from flask import request

        API_KEY = app.config['JOTFORM_API_KEY']
        FORM_ID = "212936006493860"

        url = f"https://api.jotform.com/form/{FORM_ID}/submissions?apiKey={API_KEY}&limit=1000"

        r = requests.get(url).json()

        if "content" not in r:
            return "JotForm API error: no content"

        pulled = 0

        for sub in r["content"]:
            sub_id = str(sub.get("id")).strip()
            answers = sub.get("answers", {})

            mapped = {}
            for qid, data in answers.items():
                uname = data.get("name")
                if uname:
                    mapped[uname] = data.get("answer")

            rider_first = mapped.get("riderName", {}).get("first", "")
            rider_last  = mapped.get("riderName", {}).get("last", "")
            rider_full = clean_name(f"{rider_first} {rider_last}")

            courseno = mapped.get("courseNo", "")
            ftor = mapped.get("ft", "")
            horse_1 = mapped.get("horse_1", "")
            horse_2 = mapped.get("horse_2", "")
            horse_3 = mapped.get("horse_3", "")
            notes = mapped.get("anythingWe", "")

            # --- NORMALISE COURSE SELECTION ---
            if courseno is None:
                courseno = ""
            courseno = str(courseno).strip()

            # Allow NS (No Selection) to pass through
            if courseno.upper() == "NS":
                courseno = "NS"

            # --- JOTFORM TERM/YEAR (SOURCE OF TRUTH) ---
            raw_year = mapped.get("year")
            raw_term = mapped.get("term")

            if raw_year is None or raw_term is None:
                return f"JotForm submission missing year/term for submission {sub_id}"

            if not str(raw_year).isdigit() or not str(raw_term).isdigit():
                return f"Invalid year/term in JotForm submission {sub_id}"

            term_year = int(raw_year)
            term_number = int(raw_term)

            if term_year <= 0 or term_number <= 0:
                return f"Invalid year/term values in JotForm submission {sub_id}"

            # Ignore only if BOTH rider name AND course are truly blank
            if rider_full == "" and courseno == "":
                continue

            # PREVENT DUPLICATE INSERTS BY JOTFORM ID
            existing_by_id = CourseFormSubmission.query.filter_by(jotform_id=sub_id).first()
            if existing_by_id:
                continue

            # NEW RIDER → CREATE ENTRY (NS allowed)
            entry = CourseFormSubmission(
                jotform_id=sub_id,
                rider_name=rider_full,
                courseno=courseno,
                original_course=courseno,
                current_course=courseno,
                ftor=ftor,
                horse_1=horse_1,
                horse_2=horse_2,
                horse_3=horse_3,
                notes=notes,
                term_year=term_year,
                term_number=term_number,
                submitted_at=datetime.datetime.utcnow()
            )

            db.session.add(entry)
            pulled += 1

        db.session.commit()
        db.session.expire_all()

        return redirect(url_for(
            'course_form_submissions',
            year=term_year,
            term=term_number
        ))


    @app.route('/load_riders/<course_code>')
    def load_riders(course_code):
        from sqlalchemy import and_

        year = request.args.get('year', type=int)
        term = request.args.get('term', type=int)

        print("LOAD_RIDERS CALL:", course_code, "year", year, "term", term)

        base_q = CourseFormSubmission.query.filter(
            and_(
                CourseFormSubmission.term_year == year,
                CourseFormSubmission.term_number == term,
                CourseFormSubmission.ignore_jotform.is_(False)
            )
        )

        approved_submissions = base_q.filter(
            CourseFormSubmission.status == "approved",
            CourseFormSubmission.current_course == course_code
        ).order_by(CourseFormSubmission.id.desc()).all()

        print("LOAD_RIDERS APPROVED COUNT:", len(approved_submissions))

        horses = Horse.query.order_by(Horse.horse).all()
        client_names = Client.query.all()
        client_lookup = {c.full_name: c for c in client_names}

        # ⭐ Load course reference + build lookup
        courses = CourseReference.query.all()
        course_lookup = {c.course_code: c for c in courses}

        return render_template(
            "partials/rider_table.html",
            riders=approved_submissions,
            horses=horses,
            client_lookup=client_lookup,
            course_lookup=course_lookup,   # ⭐ REQUIRED
            course_code=course_code,
            selected_year=year,
            selected_term=term
        )


    @app.route('/update_course_field/<int:id>', methods=['POST'])
    def update_course_field(id):
        data = request.get_json()
        field = data.get("field")
        value = data.get("value")

        # ⭐ ADD THESE TWO LINES HERE
        print("DEBUG FIELD RECEIVED:", repr(field))
        print("DEBUG VALUE RECEIVED:", repr(value))

        row = CourseFormSubmission.query.get(id)
        if not row:
            return "Not found", 404

        # Allowed fields (expanded)
        allowed = [
            "rider_name", "ftor", "horse_1", "horse_2", "horse_3",
            "cherbon_notes", "frequency", "start_week",
            "current_course", "status",
            "price_override", "price_locked"
        ]
        if field not in allowed:
            return "Invalid field", 400

        # ---------------------------------------------------------
        # BOOLEAN: price_locked
        # ---------------------------------------------------------
        if field == "price_locked":
            row.price_locked = str(value).lower() in ("1", "true", "yes", "on")
            db.session.commit()
            db.session.refresh(row)
            return "OK", 200

        # ---------------------------------------------------------
        # DECIMAL: price_override
        # ---------------------------------------------------------
        if field == "price_override":

            # SANITISE VALUE
            if value is not None:
                value = str(value).strip()

            # EMPTY OVERRIDE → CLEAR IT
            if value in ("", None):
                row.price_override = None

                if not row.price_locked:
                    approved = CourseFormSubmission.query.filter_by(
                        status="approved",
                        current_course=row.current_course,
                        term_year=row.term_year,
                        term_number=row.term_number
                    ).all()

                    course = CourseReference.query.filter_by(course_code=row.current_course).first()

                    if course:
                        new_price = calculate_price(
                            group_priv=course.group_priv,
                            ftor=row.ftor,
                            frequency=row.frequency,
                            rider_name=row.rider_name,
                            approved_submissions=approved
                        )
                        row.price = new_price

                db.session.commit()
                db.session.refresh(row)
                return "OK", 200

            # CONVERT SAFELY
            print("PRICE OVERRIDE RAW VALUE:", repr(value))
            try:
                override_val = Decimal(value)
            except Exception as e:
                print("DEBUG PRICE OVERRIDE FAILED:", repr(value), e)
                return "Invalid price override", 400

            # SAVE OVERRIDE + PRICE
            row.price_override = override_val
            row.price = override_val
            db.session.commit()
            db.session.refresh(row)
            return "OK", 200

        # ---------------------------------------------------------
        # WEEK SELECTOR: start_week
        # ---------------------------------------------------------
        if field == "start_week":
            row.start_week = value if value else None
            db.session.commit()
            db.session.refresh(row)
            return "OK", 200

        # ---------------------------------------------------------
        # HORSES
        # ---------------------------------------------------------
        if field in ("horse_1", "horse_2", "horse_3"):
            setattr(row, field, value)
            db.session.commit()
            db.session.refresh(row)
            return "OK", 200

        # ---------------------------------------------------------
        # CHERBON NOTES
        # ---------------------------------------------------------
        if field == "cherbon_notes":
            row.cherbon_notes = value
            db.session.commit()
            db.session.refresh(row)
            return "OK", 200

        # ---------------------------------------------------------
        # RIDER NAME
        # ---------------------------------------------------------
        if field == "rider_name":
            row.rider_name = value
            db.session.commit()
            db.session.refresh(row)
            return "OK", 200

        # ---------------------------------------------------------
        # FREQUENCY (W/F)
        # ---------------------------------------------------------
        if field == "frequency":
            row.frequency = value
            db.session.commit()
            db.session.refresh(row)
            return "OK", 200

        # ---------------------------------------------------------
        # FT/W
        # ---------------------------------------------------------
        if field == "ftor":
            row.ftor = value
            db.session.commit()
            db.session.refresh(row)
            return "OK", 200

        # ---------------------------------------------------------
        # NORMAL FIELD UPDATE (fallback)
        # ---------------------------------------------------------
        setattr(row, field, value)
        db.session.commit()
        db.session.refresh(row)

        # ---------------------------------------------------------
        # STATUS CHANGE → RECALC ALL APPROVED (RESPECT LOCK)
        # ---------------------------------------------------------
        if field == "status":
            approved = CourseFormSubmission.query.filter_by(
                status="approved",
                current_course=row.current_course,
                term_year=row.term_year,
                term_number=row.term_number
            ).all()

            for r in approved:
                if r.price_locked:
                    continue

                course = CourseReference.query.filter_by(
                    course_code=r.current_course
                ).first()
                if not course:
                    continue

                new_price = calculate_price(
                    group_priv=course.group_priv,
                    ftor=r.ftor,
                    frequency=r.frequency,
                    rider_name=r.rider_name,
                    approved_submissions=approved
                )

                if new_price is not None:
                    r.price = new_price

            db.session.commit()
            return "OK", 200

        # ---------------------------------------------------------
        # RECALC PRICE WHEN CORE FIELDS CHANGE (RESPECT LOCK)
        # ---------------------------------------------------------
        if field in ("rider_name", "ftor", "frequency", "current_course"):
            if not row.price_locked:
                approved = CourseFormSubmission.query.filter_by(
                    status="approved",
                    current_course=row.current_course,
                    term_year=row.term_year,
                    term_number=row.term_number
                ).all()

                course = CourseReference.query.filter_by(
                    course_code=row.current_course
                ).first()

                if course:
                    new_price = calculate_price(
                        group_priv=course.group_priv,
                        ftor=row.ftor,
                        frequency=row.frequency,
                        rider_name=row.rider_name,
                        approved_submissions=approved
                    )

                    if new_price is not None:
                        row.price = new_price

                db.session.commit()

            return "OK", 200

        return "OK", 200

    @app.route('/approve_course_submission/<int:id>')
    def approve_course_submission(id):
        r = CourseFormSubmission.query.get(id)
        if not r:
            return redirect(request.referrer)

        # ⭐ STEP 5 — Auto-default start week ONLY if blank
        if not r.start_week:
            r.start_week = "W1"

        # Set status
        r.status = "approved"
        db.session.commit()

        # Recalculate pricing for ALL approved riders (respect lock)
        approved = CourseFormSubmission.query.filter_by(
            status="approved",
            current_course=r.current_course,
            term_year=r.term_year,
            term_number=r.term_number
        ).all()

        for sub in approved:
            if sub.price_locked:
                continue

            course = CourseReference.query.filter_by(
                course_code=sub.current_course
            ).first()
            if not course:
                continue

            new_price = calculate_price(
                group_priv=course.group_priv,
                ftor=sub.ftor,
                frequency=sub.frequency,
                rider_name=sub.rider_name,
                approved_submissions=approved
            )

            if new_price is not None:
                sub.price = new_price

        db.session.commit()
        return redirect(request.referrer)

    @app.route('/unapprove_course_submission/<int:id>')
    def unapprove_course_submission(id):
        r = CourseFormSubmission.query.get(id)
        if r:
            r.status = "unprocessed"
            db.session.commit()
        return redirect(request.referrer)


    @app.route('/delete_course_submission/<int:id>')
    def delete_course_submission(id):
        r = CourseFormSubmission.query.get(id)
        if r:
            r.status = "deleted"
            db.session.commit()
        return redirect(request.referrer)


    @app.route('/edit_course_submission/<int:id>')
    def edit_course_submission(id):
        sub = CourseFormSubmission.query.get(id)
        if not sub:
            return "Submission not found"

        day_order = {
            "Sunday": 1,
            "Monday": 2,
            "Tuesday": 3,
            "Wednesday": 4,
            "Thursday": 5,
            "Friday": 6,
            "Saturday": 7
        }

        courses = CourseReference.query.filter_by(active=True).all()

        def sort_key(c):
            try:
                start = c.timerange.split(" - ")[0]
                h, m = map(int, start.split(":"))
                minutes = h * 60 + m
            except:
                minutes = 9999

            return (day_order.get(c.day_of_week, 99), minutes)

        courses = sorted(courses, key=sort_key)

        return render_template(
            'edit_course_submission.html',
            sub=sub,
            courses=courses,
            selected_year=sub.term_year,
            selected_term=sub.term_number
        )


   # ============================================================
   # COURSE SMS 
   # ============================================================

    @app.route('/sms_selected_riders/<course_code>', methods=['POST'])
    def sms_selected_riders(course_code):
        print("SMS ROUTE HIT:", course_code, "RAW JSON:", request.get_json())
        data = request.get_json()
        riders = data.get("riders", [])

        sent = 0
        errors = []

        for rider in riders:
            mobile = rider.get('mobile')
            name   = rider.get('name')
            rider_id = rider.get('rider_id') or rider.get('id')

            if not mobile or not rider_id:
                errors.append(f"Missing mobile or rider_id for {name}")
                continue

            pdf_link = f"https://cherbonapp.click/static/pdfs/{course_code}_{rider_id}.pdf"
            message = f"Hi, {name}'s course details are ready to view.\nPDF: {pdf_link}"

            try:
                print("DEBUG SENDER:", app.config['EQUESTRIAN_SENDER'])
                print("DEBUG MOBILE:", mobile)
                print("DEBUG NAME:", name)
                print("DEBUG RIDER_ID:", rider_id)

                send_sms_clicksend(
                    mobile,
                    message,
                    app.config['EQUESTRIAN_SENDER']
                )
                sent += 1

                log = SmsLog(
                    client_id=None,
                    guardian=None,
                    mobile=mobile,
                    message_body=message,
                    sent_at=datetime.now()
                )
                db.session.add(log)
                db.session.commit()

            except Exception as e:
                print("SMS ERROR:", e)
                errors.append(str(e))

        return jsonify({
            "success": True if sent > 0 else False,
            "message": f"SMS sent to {sent} rider(s).",
            "sent": sent,
            "errors": errors
        })

    @app.route('/view_sms_logs')
    def view_sms_logs():
        logs = SmsLog.query.order_by(SmsLog.sent_at.desc()).limit(500).all()
        return render_template('view_sms_logs.html', logs=logs)


    @app.route("/staff_add_course_submission", methods=["POST"])
    def staff_add_course_submission():
        data = request.json

        try:
            sub = CourseFormSubmission(
                rider_name=data["rider_name"],
                courseno=data.get("current_course"),    
                horse_1=data.get("horse_1"),
                horse_2=None,
                horse_3=None,
                ftor=data.get("ftor"),
                frequency=data.get("frequency"),
                start_week=data.get("start_week"),
                notes=data.get("notes"),
                cherbon_notes="",

                term_year=int(data["year"]),
                term_number=int(data["term"]),

                original_course=data.get("current_course"),
                current_course=data.get("current_course"),
                teacher_changed=False,

                status="unprocessed",
                ignore_jotform=data.get("ignore_jotform", False),

                submitted_at=datetime.utcnow()
            )

            db.session.add(sub)
            db.session.commit()

            return jsonify({"success": True})

        except Exception as e:
            print("Staff booking error:", e)
            return jsonify({"success": False, "error": str(e)})


    @app.route('/course_form_submissions')
    def course_form_submissions():
        from collections import defaultdict
        from sqlalchemy import and_

        # ---- HORSES ----
        horses = Horse.query.order_by(Horse.horse).all()

        # ---- YEARS ----
        years = [
            y for (y,) in db.session.query(CourseFormSubmission.term_year)
                .filter(CourseFormSubmission.term_year.isnot(None))
                .distinct()
                .order_by(CourseFormSubmission.term_year)
                .all()
        ]

        year = request.args.get('year', type=int)
        if year is None and years:
            year = years[-1]

        # ---- TERMS ----
        terms = [
            t for (t,) in db.session.query(CourseFormSubmission.term_number)
                .filter(
                    CourseFormSubmission.term_year == year,
                    CourseFormSubmission.term_number.isnot(None)
                )
                .distinct()
                .order_by(CourseFormSubmission.term_number)
                .all()
        ]

        term = request.args.get('term', type=int)
        if term is None and terms:
            term = terms[-1]

        # ---- BASE QUERY ----
        base_q = CourseFormSubmission.query.filter(
            and_(
                CourseFormSubmission.term_year == year,
                CourseFormSubmission.term_number == term,
                CourseFormSubmission.ignore_jotform.is_(False)
            )
        )

        all_subs = base_q.order_by(CourseFormSubmission.id.desc()).all()

        # ---- DEDUPE UNPROCESSED ----
        unprocessed_unique = {}
        for s in all_subs:
            if s.status == "unprocessed":
                unprocessed_unique[s.id] = s
        unprocessed_submissions = list(unprocessed_unique.values())

        # ---- APPROVED ----
        approved_raw = base_q.filter(
            CourseFormSubmission.status == "approved"
        ).order_by(CourseFormSubmission.id.desc()).all()

        # ---- DEDUPE APPROVED ----
        approved_unique = {}
        for s in approved_raw:
            approved_unique[s.id] = s
        approved_submissions = list(approved_unique.values())

        # ---- RIDERS BY COURSE (DEDUPED) ----
        riders_by_course = defaultdict(list)
        for r in approved_submissions:
            riders_by_course[r.current_course].append(r)

        # ---- COURSES ----
        courses = CourseReference.query.order_by(
            CourseReference.day_of_week,
            CourseReference.timerange
        ).all()

        # ---- SORT COURSES ----
        day_order = {
            'Sunday': 1,
            'Monday': 2,
            'Tuesday': 3,
            'Wednesday': 4,
            'Thursday': 5,
            'Friday': 6,
            'Saturday': 7
        }

        sorted_courses = sorted(
            courses,
            key=lambda c: (
                day_order.get(c.day_of_week, 99),
                c.timerange or "",
                c.display_label or "",
                c.course_code or ""
            )
        )

        course_lookup = {c.course_code: c for c in courses}

        # ---- MAPS ----
        submissions_map = {s.rider_name: s for s in approved_submissions}
        current_course_map = {
            s.rider_name: (s.current_course or s.original_course)
            for s in approved_submissions
        }

        # ============================================================
        # LAST TERM RIDERS LOGIC
        # ============================================================
        prev_term = term - 1
        prev_year = year

        if prev_term == 0:
            prev_term = 4
            prev_year = year - 1

        last_term_subs = CourseFormSubmission.query.filter(
            CourseFormSubmission.term_year == prev_year,
            CourseFormSubmission.term_number == prev_term,
            CourseFormSubmission.ignore_jotform.is_(False),
            CourseFormSubmission.cancelled.is_(False)
        ).with_entities(
            CourseFormSubmission.rider_name,
            CourseFormSubmission.current_course,
            CourseFormSubmission.original_course
        ).all()

        this_term_names = {s.rider_name for s in approved_submissions}

        missing_by_course = {}
        for sub in last_term_subs:
            rider = sub.rider_name
            course = sub.current_course or sub.original_course

            if not course:
                continue
            if rider in this_term_names:
                continue

            missing_by_course.setdefault(course, []).append(rider)

        # ---- CLIENTS ----
        clients = Client.query.order_by(Client.full_name).all()
        client_names = Client.query.all()
        client_lookup = {c.full_name: c for c in client_names}

        total_nominations = len(unprocessed_submissions) + len(approved_submissions)

        # ---- WEEK TOOLTIP ----
        week_tooltip = ""
        active_term = Term.query.filter_by(year=year, term_number=term).first()

        if active_term:
            week_starts = build_term_weeks(active_term)
            lines = []
            for i, dt in enumerate(week_starts, start=1):
                lines.append(f"W{i}: {dt.strftime('%d/%m/%Y')}")
            week_tooltip = "\n".join(lines)

        # ---- RENDER ----
        return render_template(
            'course_form_results.html',
            selected_year=year,
            selected_term=term,
            years=years,
            terms=terms,
            unprocessed_submissions=unprocessed_submissions,
            approved_submissions=approved_submissions,
            riders_by_course=riders_by_course,
            total_nominations=total_nominations,
            sorted_courses=sorted_courses,
            course_lookup=course_lookup,
            missing_by_course=missing_by_course,
            submissions_map=submissions_map,
            current_course_map=current_course_map,
            client_names=client_names,
            client_lookup=client_lookup,
            clients=clients,
            horses=horses,
            week_tooltip=week_tooltip
        )


    @app.route('/check_lessons_for_term')
    def check_lessons_for_term():
        year = int(request.args.get("year"))
        term_number = int(request.args.get("term"))

        term = Term.query.filter_by(
            year=year,
            term_number=term_number
        ).first()

        if not term:
            return jsonify(success=False, error="Term not found")

        # FAST: only fetch the columns we need
        rows = db.session.query(
            Lesson.course_code,
            Lesson.time_frame,
            Lesson.client
        ).filter(
            Lesson.lesson_date >= term.start_date,
            Lesson.lesson_date <= term.end_date
        ).all()

        added_map = {}
        for course_code, tf, rider in rows:
            course_code = (course_code or "").strip()
            tf = (tf or "").strip()
            rider = (rider or "").strip()

            if course_code and tf and rider:
                added_map[f"{course_code}|{tf}|{rider}"] = True

        return jsonify(success=True, added=added_map)

    @app.route('/update_course_submission/<int:id>', methods=['POST'])
    def update_course_submission(id):
        sub = CourseFormSubmission.query.get(id)
        if not sub:
            return "Submission not found"

        # Update the course
        new_course = request.form.get("current_course")
        if new_course:
            sub.current_course = new_course

        # Update FTOR
        new_ftor = request.form.get("ftor")
        if new_ftor:
            sub.ftor = new_ftor

        # Update frequency
        new_freq = request.form.get("frequency")
        if new_freq:
            sub.frequency = new_freq

        db.session.commit()

        return redirect(url_for(
            'course_form_submissions',
            year=sub.term_year,
            term=sub.term_number
        ))


    @app.route("/daily-summary", methods=["GET", "POST"])
    def daily_summary():
        # Determine selected FY
        selected_fy = request.values.get("fy")

        # Default FY if none selected
        if not selected_fy:
            today = date.today()
            if today.month >= 7:
                selected_fy = f"{today.year}-{today.year+1}"
            else:
                selected_fy = f"{today.year-1}-{today.year}"

        # Build FY list starting from 2022
        fy_years = list(range(2022, date.today().year + 2))

        # Handle SAVE (POST)
        if request.method == "POST":
            for key, value in request.form.items():
                if key.startswith("field1_"):
                    date_str = key.replace("field1_", "")
                    d = date.fromisoformat(date_str)

                    row = DailyEvent.query.filter_by(date=d, fy=selected_fy).first()
                    if not row:
                        row = DailyEvent(date=d, fy=selected_fy)
                        db.session.add(row)

                    row.field1 = value or None

                if key.startswith("field2_"):
                    date_str = key.replace("field2_", "")
                    d = date.fromisoformat(date_str)

                    row = DailyEvent.query.filter_by(date=d, fy=selected_fy).first()
                    if not row:
                        row = DailyEvent(date=d, fy=selected_fy)
                        db.session.add(row)

                    row.field2 = value or None

            db.session.commit()
            return redirect(url_for("daily_summary", fy=selected_fy))

        # GET → Build daily summary data
        daily_data = build_daily_summary(selected_fy)

        return render_template(
            "daily_summary.html",
            selected_fy=selected_fy,
            fy_years=fy_years,
            daily_data=daily_data
        )




    @app.route('/courses_menu')
    def courses_menu():
        return render_template('courses_menu.html')

    @app.route("/admin_delete_user/<username>")
    @login_required
    @role_required("admin", "management")
    def admin_delete_user(username):
        user = Users.query.filter_by(username=username).first()
        if not user:
            return f"User '{username}' does not exist"

        db.session.delete(user)
        db.session.commit()
        return f"User '{username}' deleted"

    @app.route("/print/lessons/<date>")
    def print_lessons(date):
        from datetime import datetime
        from collections import defaultdict

        # -----------------------------
        # PARSE DATE
        # -----------------------------
        lesson_date = datetime.strptime(date, "%Y-%m-%d").date()
        dow = lesson_date.strftime("%A")
        pretty_date = lesson_date.strftime("%d %B %Y")

        # -----------------------------
        # FETCH ALL LESSON ROWS
        # -----------------------------
        lessons = (
            Lesson.query
            .filter_by(lesson_date=lesson_date)
            .order_by(Lesson.time_frame)
            .all()
        )

        # -----------------------------
        # FILTER OUT NON-LESSON TYPES
        # -----------------------------
        SAFE_TYPES = ("Payment", "Voucher CR", "Camp")
        lessons = [l for l in lessons if l.lesson_type not in SAFE_TYPES]

        # -----------------------------
        # BUILD CLEAN DATA DICTIONARIES
        # -----------------------------
        data = []
        for l in lessons:
            client = Client.query.filter_by(full_name=l.client).first()

            # SAFE DISCLAIMER
            raw = str(getattr(client, "disclaimer", "")).strip()
            disclaimer_val = int(raw) if raw.isdigit() else 0

            # SAFE BALANCE
            raw_balance = str(getattr(l, "balance", "")).strip()
            if raw_balance.lower() == "none" or raw_balance == "":
                balance = 0.0
            else:
                try:
                    balance = float(raw_balance)
                except:
                    balance = 0.0

            # CLEAN TIME FRAME
            tf = (l.time_frame or "").strip().replace("–", "-").replace("—", "-")

            # SKIP ANYTHING WITH NO TIME
            if not tf or "-" not in tf:
                continue

            # SAFE PAYMENT
            raw_payment = getattr(l, "payment", 0)
            try:
                payment = float(raw_payment) if raw_payment not in (None, "", "None") else 0.0
            except:
                payment = 0.0

            # SAFE PRICE
            raw_price = getattr(l, "price_pl", 0)
            try:
                price = float(raw_price) if raw_price not in (None, "", "None") else 0.0
            except:
                price = 0.0

            data.append({
                "time_frame": tf,
                "lesson_type": (l.lesson_type or "").strip(),
                "group_priv": (l.group_priv or "").strip().upper(),

                "client_name": l.client or "",
                "freq": getattr(l, "freq", "") or "",
                "att": getattr(l, "attendance", False),

                "payment": payment,
                "price": price,
                "balance": balance,

                "age": getattr(client, "age", "") or "",
                "guardian": getattr(client, "guardian_name", "") or "",
                "mobile": getattr(client, "mobile", "") or "",
                "weight": getattr(client, "weight_kg", "") or "",
                "height": getattr(client, "height_cm", "") or "",
                "notes": getattr(client, "notes", "") or "",
                "disclaimer": disclaimer_val,

                "horse": getattr(l, "horse", "") or "",
            })

        # -----------------------------
        # PRIVATE LESSON INDEXING
        # -----------------------------
        private_counter = defaultdict(int)
        for d in data:
            if d["group_priv"] == "P":
                key = (d["time_frame"], d["lesson_type"])
                private_counter[key] += 1
                d["priv_index"] = private_counter[key]
            else:
                d["priv_index"] = 0

        # -----------------------------
        # SAFE TIME PARSER
        # -----------------------------
        def parse_start(tf):
            try:
                start = tf.split("-")[0].strip()
                h, m = start.split(":")
                return int(h) * 60 + int(m)
            except:
                return 99999

        # -----------------------------
        # SPLIT ARENA VS OTHERS
        # -----------------------------
        arena = [d for d in data if d["lesson_type"].lower().startswith("arena")]
        others = [d for d in data if not d["lesson_type"].lower().startswith("arena")]

        def safe_sort_key(tf):
                if not tf:  # no time (e.g. Camp)
                        return 999999  # push to bottom, or -1 if you want top
                return parse_start(tf)


        arena.sort(key=lambda x: safe_sort_key(x["time_frame"]))
        others.sort(key=lambda x: safe_sort_key(x["time_frame"]))

        # -----------------------------
        # GROUP BLOCKS SAFELY
        # -----------------------------
        def group_blocks(rows):
                blocks = defaultdict(list)
                for r in rows:
                        key = (r["time_frame"], r["lesson_type"], r["group_priv"], r["priv_index"])
                        blocks[key].append(r)

                grouped = []
                for (time, ltype, gp, priv_i), riders in sorted(
                        blocks.items(),
                        key=lambda k: parse_start(k[0][0])
                ):
                        grouped.append({
                                "time": time,
                                "lesson_type": ltype,
                                "group_priv": gp,
                                "riders": sorted(riders, key=lambda x: x["client_name"].lower())
                        })
                return grouped

        arena_blocks = group_blocks(arena)
        other_blocks = group_blocks(others)

        # -----------------------------
        # RENDER TEMPLATE
        # -----------------------------
        return render_template(
            "print_lessons.html",
            dow=dow,
            pretty_date=pretty_date,
            arena_blocks=arena_blocks,
            other_blocks=other_blocks,
        )



    @app.route('/download_all_riders_week')
    def download_all_riders_week():
        # Real weekday order
        weekday_order = {
            "Sunday": 1,
            "Monday": 2,
            "Tuesday": 3,
            "Wednesday": 4,
            "Thursday": 5,
            "Friday": 6,
            "Saturday": 7
        }

        # Pull all course references
        courses = CourseReference.query.all()

        # Sort by real weekday + timerange
        courses = sorted(
            courses,
            key=lambda c: (weekday_order.get(c.day_of_week, 99), c.timerange)
        )

        lines = []

        for cref in courses:
            lines.append(f"{cref.day_of_week} {cref.timerange} {cref.course_code} ")
            lines.append("")

            subs = CourseFormSubmission.query.filter(
                CourseFormSubmission.current_course == cref.course_code,
                CourseFormSubmission.ignore_jotform.is_(False)
            ).all()

            groups = {"A": set(), "B": set(), "C": set()}

            for r in subs:
                if r.term_status in groups:
                    groups[r.term_status].add(r.rider_name)

            for k in groups:
                groups[k] = sorted(groups[k], key=lambda x: x.lower())

            for status in ["A", "B", "C"]:
                if groups[status]:
                    lines.append(status)
                    for name in groups[status]:
                        lines.append(f"- {name}")
                    lines.append("")

            lines.append("")

        text_output = "\n".join(lines)

        return Response(
            text_output,
            mimetype="text/plain",
            headers={
                "Content-Disposition": "attachment; filename=weekly_rider_list.txt"
            }
        )


    @app.route('/sms_next_term')
    def sms_next_term():
        selected_year = request.args.get('year', type=int)
        selected_term = request.args.get('term', type=int)

        # Compute previous term
        prev_term = selected_term - 1
        prev_year = selected_year

        if prev_term == 0:
            prev_term = 4
            prev_year -= 1

        class RiderObj:
            def __init__(self, id, rider_name, guardian_name, mobile, term_status):
                self.id = id
                self.rider_name = rider_name
                self.guardian_name = guardian_name
                self.mobile = mobile
                self.term_status = term_status

        def build_rider_objects(rows):
            riders = []
            for r in rows:
                client = Client.query.filter(
                    Client.full_name.ilike(r.rider_name)
                ).first()

                if not client:
                    continue

                riders.append(
                    RiderObj(
                        r.id,
                        r.rider_name,
                        client.guardian_name,
                        client.mobile,
                        r.term_status
                    )
                )
            return riders

        # A riders from previous term
        a_raw = CourseFormSubmission.query.filter(
            CourseFormSubmission.term_year == prev_year,
            CourseFormSubmission.term_number == prev_term,
            CourseFormSubmission.term_status == 'A',
            CourseFormSubmission.ignore_jotform.is_(False)
        ).all()

        a_riders = build_rider_objects(a_raw)

        # B riders from selected term
        b_raw = CourseFormSubmission.query.filter(
            CourseFormSubmission.term_year == selected_year,
            CourseFormSubmission.term_number == selected_term,
            CourseFormSubmission.term_status == 'B',
            CourseFormSubmission.ignore_jotform.is_(False)
        ).all()

        b_riders = build_rider_objects(b_raw)

        # All riders already in selected term (ANY status) by NAME
        booked_names = {
            r.rider_name for r in CourseFormSubmission.query.filter(
                CourseFormSubmission.term_year == selected_year,
                CourseFormSubmission.term_number == selected_term,
                CourseFormSubmission.ignore_jotform.is_(False)
            ).all()
        }

        combined = a_riders + b_riders

        # Remove anyone who appears in selected term at all (by name)
        filtered = [r for r in combined if r.rider_name not in booked_names]

        # Deduplicate by rider name
        unique = {r.rider_name: r for r in filtered}
        riders = list(unique.values())
        riders.sort(key=lambda r: r.rider_name.lower())

        return render_template(
            "sms_page.html",
            riders=riders,
            selected_year=selected_year,
            selected_term=selected_term
        )

    @app.route('/term/status/<int:id>', methods=['GET', 'POST'])
    def edit_term_status(id):
        rider = CourseFormSubmission.query.get_or_404(id)

        if request.method == 'POST':
            rider.term_status = request.form.get('term_status')

            # Only store return year/term if status = B
            if rider.term_status == 'B':
                rider.return_year = request.form.get('return_year')
                rider.return_term = request.form.get('return_term')
            else:
                rider.return_year = None
                rider.return_term = None

            rider.status_notes = request.form.get('status_notes')

            db.session.commit()
            flash("Status updated", "success")

            # Redirect back to the main submissions page
            return redirect(url_for(
                'course_form_submissions',
                year=rider.term_year,
                term=rider.term_number
            ))

        return render_template('edit_term_status.html', rider=rider)


    @app.route("/print/horses/<date>")
    def print_horses(date):
        from datetime import datetime
        from collections import defaultdict

        # -----------------------------
        # PARSE DATE
        # -----------------------------
        lesson_date = datetime.strptime(date, "%Y-%m-%d").date()
        pretty_date = lesson_date.strftime("%d %B %Y")

        # -----------------------------
        # FETCH ALL LESSON ROWS
        # -----------------------------
        lessons = (
            Lesson.query
            .filter_by(lesson_date=lesson_date)
            .order_by(Lesson.time_frame)
            .all()
        )

        # -----------------------------
        # FILTER OUT NON-LESSON TYPES
        # -----------------------------
        SAFE_TYPES = ("Payment", "Voucher CR", "Camp")
        lessons = [l for l in lessons if l.lesson_type not in SAFE_TYPES]

        # -----------------------------
        # BUILD CLEAN DATA
        # -----------------------------
        data = []
        for l in lessons:
            client = Client.query.filter_by(full_name=l.client).first()

            tf = (l.time_frame or "").strip().replace("–", "-").replace("—", "-")
            if not tf or "-" not in tf:
                continue

            data.append({
                "time_frame": tf,
                "lesson_type": (l.lesson_type or "").strip(),
                "group_priv": (l.group_priv or "").strip().upper(),
                "client_name": l.client or "",
                "att": getattr(l, "attendance", False),
                "teacher": getattr(l, "teacher", "") or "",
                "horse": getattr(l, "horse", "") or "",
                "lesson_id": l.lesson_id
            })

        # -----------------------------
        # SAFE TIME PARSER
        # -----------------------------
        def parse_start(tf):
            try:
                start = tf.split("-")[0].strip()
                h, m = start.split(":")
                return int(h) * 60 + int(m)
            except:
                return 99999

        # -----------------------------
        # GROUP BY TIME + LESSON TYPE + PRIV
        # -----------------------------
        blocks = defaultdict(list)
        for d in data:
            key = (d["time_frame"], d["lesson_type"], d["group_priv"])
            blocks[key].append(d)

        grouped = []
        for (time, ltype, gp), riders in sorted(
            blocks.items(),
            key=lambda k: parse_start(k[0][0])
        ):
            grouped.append({
                "time": time,
                "lesson_type": ltype,
                "group_priv": gp,
                "riders": sorted(riders, key=lambda x: x["horse"].lower())
            })

        # -----------------------------
        # LOAD TEACHER BLOCKS
        # -----------------------------
        teacher_blocks = TeacherBlock.query.filter_by(date=date).all()

        teacher_blocks_json = [
            {
                "id": tb.id,
                "date": tb.date,
                "block_key": tb.block_key,
                "horse": tb.horse,
                "teacher_name": tb.teacher_name,
                "notes": tb.notes
            }
            for tb in teacher_blocks
        ]

        # -----------------------------
        # RENDER TEMPLATE
        # -----------------------------
        return render_template(
            "horse_print.html",
            date=pretty_date,
            grouped=grouped,
            teacher_blocks=teacher_blocks_json
        )



    @app.post("/recalculate_all")
    def recalculate_all():
        try:
            recalc_all_lessons()
            return jsonify(success=True, message="All lesson balances recalculated.")
        except Exception as e:
            return jsonify(success=False, error=str(e))

# -----------------------------
# TERM ROUTES
# -----------------------------


    @app.route('/send_sms', methods=['POST'])
    def send_sms():
        data = request.get_json()

        rider_ids = data.get("rider_ids", [])
        message = data.get("message", "").strip()

        if not message:
            return jsonify({"success": False, "error": "Message is empty"}), 400

        results = []

        # Build rider list (for sorting + display)
        riders = []

        for rid in rider_ids:
            submission = CourseFormSubmission.query.get(rid)
            if not submission:
                results.append({"id": rid, "status": "not_found"})
                continue

            riders.append(submission)

            client = Client.query.filter(
                Client.full_name.ilike(submission.rider_name)
            ).first()

            if not client or not client.mobile:
                results.append({"id": rid, "status": "no_mobile"})
                continue

            mobile = client.mobile
            sender_number = app.config['EQUESTRIAN_SENDER']

            try:
                ok = send_sms_clicksend(mobile, message, sender_number)
                if ok:
                    results.append({"id": rid, "status": "sent"})
                else:
                    results.append({"id": rid, "status": "error"})
            except Exception as e:
                results.append({"id": rid, "status": "error", "detail": str(e)})

        # ⭐ SORT RIDERS ALPHABETICALLY
        riders.sort(key=lambda r: r.rider_name.lower())

        return jsonify({
            "success": True,
            "results": results,
            "riders": [
                {
                    "id": r.id,
                    "rider_name": r.rider_name
                } for r in riders
            ]
        })

    @app.route('/terms')
    def terms():
        all_terms = Term.query.order_by(Term.year.desc(), Term.term_number.desc()).all()
        return render_template('terms.html', terms=all_terms)

    @app.route('/terms/add', methods=['POST'])
    def add_term():
        year = request.form['year']
        term_number = request.form['term_number']
        start_date = request.form['start_date']
        end_date = request.form['end_date']

        week_pattern = request.form['week_pattern']
        weeks = int(request.form['weeks'])

        start_day = request.form.get('start_day')
        end_day = request.form.get('end_day')

        if week_pattern != "Custom":
            start_day = None
            end_day = None

        t = Term(
            year=year,
            term_number=term_number,
            start_date=start_date,
            end_date=end_date,
            week_pattern=week_pattern,
            start_day=start_day,
            end_day=end_day,
            weeks=weeks
        )

        db.session.add(t)
        db.session.commit()

        return redirect(url_for('terms'))

    @app.route('/terms/activate/<int:id>')
    def activate_term(id):
        Term.query.update({Term.active: False})
        t = Term.query.get(id)
        t.active = True
        db.session.commit()
        return redirect(url_for('terms'))

    @app.route('/terms/delete/<int:id>')
    def delete_term(id):
        t = Term.query.get(id)
        db.session.delete(t)
        db.session.commit()
        return redirect(url_for('terms'))






    # ---------------------------------------------------------
    # ROUTES (ALL INSIDE create_app)
    # ---------------------------------------------------------

    @app.post("/update_client_field")
    def update_client_field():
        data = request.get_json()
        client_id = data.get("client_id")
        field = data.get("field")
        value = data.get("value")

        # Allowed editable fields (EXCLUDES client name + disclaimer)
        allowed = {
            "guardian_name",
            "mobile",
            "age",
            "weight_kg",
            "height_cm",
            "email_primary",
            "email_secondary",
            "guardian2_name",
            "mobile2",
            "email_guardian2",
            "ndis_number",
            "ndis_code",
            "notes",
            "notes2",
            "disclaimer"
        }

        if field not in allowed:
            return jsonify(success=False, error="Invalid field")

        client = Client.query.get(client_id)
        if not client:
            return jsonify(success=False, error="Client not found")

        # Convert numeric fields safely
        numeric_fields = {"age", "weight_kg", "height_cm"}
        if field in numeric_fields:
            try:
                value = int(value) if value else None
            except:
                return jsonify(success=False, error="Invalid number")

        setattr(client, field, value)
        db.session.commit()

        return jsonify(success=True)





    @app.route('/notifications/<int:webhook_id>')
    def process_notification(webhook_id):
        submission = db.session.query(IncomingSubmission).get_or_404(webhook_id)

        # Always parse in FULL mode for conflict detection
        parsed = parse_jotform_payload(
            submission.raw_payload,
            forced_submission_id=submission.id,
            mode="full"
        )

        riders = parsed["riders"]
        disclaimer = parsed["disclaimer"]

        # Store submission-level disclaimer
        submission.universal_disclaimer = disclaimer or None
        db.session.commit()

        # DO NOT FILTER RIDERS — index must remain stable
        valid_riders = riders

        # No riders? Mark ignored
        if not valid_riders:
            submission.processed = True
            submission.ignored = True
            submission.processed_at = datetime.utcnow()
            db.session.commit()
            return redirect(url_for('notifications'))

        # ---------------------------------------------------------
        # CONFLICT DETECTION — DO NOT RETURN EARLY
        # ---------------------------------------------------------
        conflict_index = None

        for i, rider in enumerate(valid_riders, start=1):
            if rider.get("resolved"):
                continue

            if rider.get("matches") and len(rider["matches"]) >= 1:
                conflict_index = i
                break

        # If conflict found → redirect AFTER full parse
        if conflict_index:
            return redirect(url_for(
                'resolve_conflict',
                submission_id=submission.id,
                rider_index=conflict_index
            ))

        # ---------------------------------------------------------
        # NO CONFLICT → NORMAL PROCESSING PAGE
        # ---------------------------------------------------------
        return render_template(
            'process_notification.html',
            submission=submission,
            clients=valid_riders
        )

    @app.route("/summaries", methods=["GET"])
    def summaries_page():
        fy_list = generate_financial_years(start_year=2022)
        selected_fy = request.args.get("fy")

        sundays = None
        weekly_data = None

        if selected_fy:
            sundays = get_sundays_for_financial_year(selected_fy)
            weekly_data = build_weekly_summary(sundays, selected_fy)

        return render_template(
            "summaries.html",
            fy_list=fy_list,
            selected_fy=selected_fy,
            sundays=sundays,
            weekly_data=weekly_data
        )

    @app.route('/invite_submissions')
    def invite_submissions():
        INVITE_FORM_ID = "253599154628066"

        subs = (
            db.session.query(IncomingSubmission)
            .filter(IncomingSubmission.form_id == INVITE_FORM_ID)
            .order_by(IncomingSubmission.received_at.desc())
            .all()
        )

        return render_template('invite_submissions.html', subs=subs)

    @app.route('/pending_lessons')
    def pending_lessons():
        # Get all invites that are not completed
        invites = (
            db.session.query(LessonInvite)
            .filter(LessonInvite.status != "completed")
            .order_by(LessonInvite.id.desc())
            .all()
        )

        # Get all unprocessed submissions
        submissions = (
            db.session.query(IncomingSubmission)
            .filter_by(processed=False)
            .all()
        )

        # Build lookup: invite_token → submission model
        submission_lookup = {}
        for sub in submissions:

            # Ignore submissions from the disclaimer form
            # Your SMS invite form ID = 253599154628066
            if sub.form_id != "253599154628066":
                continue

            try:
                riders = parse_jotform_payload(sub.raw_payload, forced_submission_id=sub.id)
                for rider in riders:
                    token = rider.get("invite_token")
                    if token:
                        submission_lookup[token] = sub
            except Exception:
                continue

        # Build pending list for template
        pending = []
        for inv in invites:
            sub = submission_lookup.get(inv.token)
            # If we found a matching submission, update invite status
            if sub and inv.status in ["waiting", "form_received"]:
                inv.status = "process"
                db.session.commit()

            parsed = None
            if sub:
                try:
                    riders = parse_jotform_payload(sub.raw_payload, forced_submission_id=sub.id)
                    parsed = riders[0] if riders else None
                except Exception:
                    parsed = None

            pending.append({
                "invite": inv,
                "submission": parsed,   # template‑safe dict
                "raw": sub              # optional model reference
            })

        return render_template("pending_lessons.html", pending=pending)

    @app.route("/equestrian_sms")
    def equestrian_sms():
        return render_template("equestrian_sms.html")

    @app.route("/equestrian/sms/send", methods=["POST"])
    def equestrian_sms_send():
        data = request.get_json()

        message = data.get("message", "")
        numbers = data.get("numbers", [])

        sender = app.config.get("EQUESTRIAN_SENDER", None)

        # No unsubscribe list for equestrian (yet)
        filtered = numbers[:]   # copy all numbers
        skipped = []

        sent_numbers = []
        failed_numbers = []

        for num in filtered:
            ok = send_sms_clicksend(num, message, sender)
            if ok:
                sent_numbers.append(num)
            else:
                failed_numbers.append(num)

        return jsonify({
            "ok": True,
            "sent": len(sent_numbers),
            "skipped": len(skipped),
            "failed": len(failed_numbers),
            "sent_numbers": sent_numbers,
            "skipped_numbers": skipped,
            "failed_numbers": failed_numbers,
            "status": (
                f"Sent {len(sent_numbers)} messages. "
                f"Failed {len(failed_numbers)}."
            )
        })


    @app.route("/equestrian_bulk_sms")
    def equestrian_bulk_sms():
        return render_template("equestrian_bulk_sms.html")

    @app.route("/equestrian/bulk_sms/send", methods=["POST"])
    def equestrian_bulk_sms_send():
        data = request.get_json()

        template = data.get("template", "").strip()
        rows = data.get("rows", [])
        fields = data.get("fields", [])

        sender = app.config.get("EQUESTRIAN_SENDER")

        sent_numbers = []
        failed_numbers = []
        skipped_numbers = []

        if not template:
            return jsonify({
                "ok": False,
                "status": "Template is empty.",
                "sent": 0,
                "failed": 0,
                "skipped": 0,
                "sent_numbers": [],
                "failed_numbers": [],
                "skipped_numbers": []
            })

        if not rows:
            return jsonify({
                "ok": False,
                "status": "No rows received from client.",
                "sent": 0,
                "failed": 0,
                "skipped": 0,
                "sent_numbers": [],
                "failed_numbers": [],
                "skipped_numbers": []
            })

        if "mobile" not in fields:
            return jsonify({
                "ok": False,
                "status": "CSV does not contain 'mobile' column.",
                "sent": 0,
                "failed": 0,
                "skipped": len(rows),
                "sent_numbers": [],
                "failed_numbers": [],
                "skipped_numbers": [r.get("mobile", "") for r in rows]
            })

        for row in rows:
            mobile = (row.get("mobile") or "").strip()
            if not mobile:
                skipped_numbers.append(mobile)
                continue

            personalised = template
            for field in fields:
                placeholder = f"{{{field}}}"
                if placeholder in personalised:
                    personalised = personalised.replace(placeholder, row.get(field, "") or "")

            ok = send_sms_clicksend(mobile, personalised, sender)
            if ok:
                sent_numbers.append(mobile)
            else:
                failed_numbers.append(mobile)

        status = (
            f"Sent {len(sent_numbers)} messages. "
            f"Failed {len(failed_numbers)}. "
            f"Skipped {len(skipped_numbers)}."
        )

        return jsonify({
            "ok": True,
            "status": status,
            "sent": len(sent_numbers),
            "failed": len(failed_numbers),
            "skipped": len(skipped_numbers),
            "sent_numbers": sent_numbers,
            "failed_numbers": failed_numbers,
            "skipped_numbers": skipped_numbers
        })

    def archive_wedding_sms_numbers(numbers):
        from datetime import datetime

        pending_path = os.path.join(WEDDING_SMS_ROOT, "wedding_sms_pending.txt")
        archive_path = os.path.join(
            WEDDING_SMS_ROOT,
            f"wedding_sms_sent_{datetime.now().strftime('%Y-%m-%d')}.txt"
        )


        # Append all numbers to archive
        with open(archive_path, "a", encoding="utf-8") as f:
            for num in numbers:
                f.write(num + "\n")

        # Clear pending file
        with open(pending_path, "w", encoding="utf-8") as f:
            f.write("")

    @app.get("/wedding/sms/pending")
    def wedding_sms_pending():
        path = os.path.join(WEDDING_SMS_ROOT, "wedding_sms_pending.txt")


        try:
            with open(path, "r", encoding="utf-8") as f:
                numbers = [line.strip() for line in f.readlines() if line.strip()]
        except FileNotFoundError:
            numbers = []

        return {"numbers": numbers}


    @app.route('/wedding/sms/send', methods=['POST'])
    def wedding_sms_send():
        data = request.get_json()

        message = data.get("message", "")
        numbers = data.get("numbers", [])

        sender = app.config['WEDDING_SENDER']

        # Load unsubscribe list
        base = os.path.dirname(os.path.abspath(__file__))
        unsub_path = os.path.join(base, "unsubscribe", "wedding_unsubscribe.txt")

        unsub = set()
        if os.path.exists(unsub_path):
            with open(unsub_path, "r") as f:
                unsub = {line.strip() for line in f if line.strip()}

        # Filter numbers
        filtered = []
        skipped = []

        for num in numbers:
            if num in unsub:
                skipped.append(num)
            else:
                filtered.append(num)

        # Send SMS to filtered numbers
        sent_numbers = []
        failed_numbers = []

        for num in filtered:
            ok = send_sms_clicksend(num, message, sender)
            if ok:
                sent_numbers.append(num)
            else:
                failed_numbers.append(num)

        # ---------------------------------------------------------
        # ARCHIVE ALL NUMBERS (Option A)
        # ---------------------------------------------------------
        archive_wedding_sms_numbers(numbers)

        return jsonify({
            "ok": True,
            "sent": len(sent_numbers),
            "skipped": len(skipped),
            "failed": len(failed_numbers),
            "sent_numbers": sent_numbers,
            "skipped_numbers": skipped,
            "failed_numbers": failed_numbers,
            "status": (
                f"Sent {len(sent_numbers)} messages. "
                f"Skipped {len(skipped)} unsubscribed numbers. "
                f"Failed {len(failed_numbers)}."
            )
        })



    @app.post("/recalculate_client_cascade")
    def recalculate_client_cascade_route():
        client = request.form.get("client")

        try:
            recalc_client_cascade(client)
            flash(f"Cascading recalculation completed for {client}.", "success")
        except Exception as e:
            flash(f"Error during cascading recalculation: {e}", "danger")

        return redirect(url_for("client_view", client_filter=client), code=303)


    @app.route('/api/teacher_times.json')
    def api_all_teacher_times():
        return {"teacher_times": teacher_times_map()}



    @app.route('/')
    def index():

        if current_user.is_authenticated:
            return redirect(url_for("dashboard"))

        return redirect(
            url_for("hub.appointments_public_v2")
        )

    @app.route('/dashboard')
    @login_required
    @role_required("admin", "management")
    def dashboard():
        return render_template("index.html")


    @app.post('/api/add_client')
    def api_add_client():
        data = request.json

        new_client = Client(
            full_name=data.get("full_name"),
            weight_kg=data.get("weight_kg"),
            height_cm=data.get("height_cm"),
            mobile=data.get("mobile"),
            email_primary=data.get("email_primary"),
            notes=data.get("notes"),
            age=data.get("age"),
        )

        db.session.add(new_client)
        db.session.commit()

        return {
            "status": "ok",
            "client_id": new_client.client_id
        }


    @app.get('/api/test')
    def api_test():
        print("TEST ROUTE HIT")
        return {"status": "ok"}


    @app.route("/pdf/<date>")
    def pdf_for_date(date):
        # 1. Render the HTML using the existing lessons_by_date logic
        with app.test_request_context(f"/lessons_by_date?date={date}"):
            ctx = build_lessons_context(selected_date, selected_date_str)
            html = render_template(
                "lessons_by_date.html",
                grouped_lessons=ctx["grouped_lessons"],
                selected_date=selected_date_str,
                weekday_int=selected_date.weekday(),
                horse_list=ctx["horse_list"],
                horse_schedule=ctx["horse_schedule"],
                teacher_names=ctx["teacher_names"],
                block_tag_lookup=ctx["block_tag_lookup"],
                client_horse_history=ctx["client_horse_history"],
                invoice_clients=ctx["invoice_clients"],
                clients=ctx["clients"],
                teacher_times=teacher_times_map(),
                teacher_horse_usage=ctx["teacher_horse_usage"],
                times=ctx["times"],
                get_static_teachers=get_static_teachers,
                client_lookup=ctx["client_lookup"],
                slot_map=ctx["slot_map"],
                teacher_blocks=ctx["teacher_blocks"]   # ⭐ REQUIRED FOR CLONED TEACHER ROWS
            )

        # 2. Generate PDF using Chromium
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page()
            page.set_content(html)
            pdf_bytes = page.pdf(format="A4", landscape=True)
            browser.close()

        # 3. Return PDF to browser
        resp = make_response(pdf_bytes)
        resp.headers["Content-Type"] = "application/pdf"
        resp.headers["Content-Disposition"] = f"inline; filename=lessons_{date}.pdf"
        return resp


    def build_lessons_context(selected_date, selected_date_str):
        """
        Takes a date + its string form and returns the full context
        needed by lessons_by_date.html.
        """
        grouped_lessons = {}
        horse_list = [to_proper_case(h.horse) for h in get_static_horses()]
        horse_schedule = defaultdict(list)
        client_horse_history = defaultdict(list)
        times = [t.timerange for t in db.session.query(Time).order_by(Time.timerange).all()]
        teacher_names = [t.teacher for t in get_static_teachers()]
        block_tag_lookup = {}
        invoice_clients = []
        if selected_date:
            lesson_rows = (
                db.session.query(Lesson)
                .filter(
                    Lesson.lesson_date == selected_date,
                    Lesson.lesson_type.notin_(["Payment", "Voucher CR"])
                )
                .order_by(Lesson.time_frame)
                .all()
            )
        else:
            lesson_rows = []

        # Load per-lesson T1–T5 overrides
        override_rows = (
            db.session.query(LessonTeacherTag)
            .filter_by(lesson_date=selected_date)
            .all()
        )

        lesson_tag_overrides = {
            row.lesson_id: {
                "T1": row.t1,
                "T2": row.t2,
                "T3": row.t3,
                "T4": row.t4,
                "T5": row.t5,
            }
            for row in override_rows
        }


        # Populate horse_schedule from lesson_rows
        for lesson in lesson_rows:
            horse_name = to_proper_case(lesson.horse)
            att = (lesson.attendance or '').strip().upper()
            time_frame = (lesson.time_frame or '').strip()

            if horse_name and time_frame and att != 'C':
                horse_schedule[horse_name].append(time_frame)

        # Build time lookup
        time_lookup = {norm(t.timerange): t for t in db.session.query(Time).all()}

        # Build client lookup
        client_lookup = {}
        clients = db.session.query(Client).all()

        for c in clients:
            full = c.full_name or ''
            key = normalize_name_for_lookup(full)
            client_lookup[key] = c
            client_lookup[(full or '').lower().replace(' ', '')] = c

        # Group lessons
        grouped = defaultdict(list)
        for lesson in lesson_rows:
            time_key = norm(lesson.time_frame)
            time_obj = time_lookup.get(time_key)
            client_key = normalize_name_for_lookup(lesson.client or '')
            client_obj = client_lookup.get(client_key)

            if not client_obj:
                alt_key = (lesson.client or '').lower().replace(' ', '')
                client_obj = client_lookup.get(alt_key)

            timerange_display = time_obj.timerange if time_obj else (lesson.time_frame or '—')
            group_key = (timerange_display, lesson.lesson_type or '', lesson.group_priv or '')
            grouped[group_key].append((lesson, client_obj))

        # Sorting helper
        def time_sort_key(timerange):
            try:
                return datetime.strptime(timerange.split('-')[0].strip(), '%H:%M').time()
            except Exception:
                return time.min

        sorted_keys = sorted(
            grouped.keys(),
            key=lambda k: (0 if (k[1] or '').lower() == 'arena' else 1, time_sort_key(k[0]))
        )

        grouped_lessons = {
            k: sorted(grouped[k], key=lambda pair: ((pair[1].full_name if pair[1] else pair[0].client) or '').lower())
            for k in sorted_keys
        }

        # Build block_tag_lookup from DB
        block_tag_lookup = {}
        rows = db.session.query(LessonBlockTag).filter_by(lesson_date=selected_date).all()
        for r in rows:
            key = norm_timerange_key(r.time_range)
            tags = [t.strip() for t in (r.teacher_tags or '').split(',') if t.strip()]
            block_tag_lookup[key] = tags

        # Apply fallback tags based on lesson type
        for (timerange, lesson_type, group_priv), lesson_group in grouped_lessons.items():
            block_key = norm_timerange_key(timerange)
            if block_key not in block_tag_lookup:
                if (lesson_type or '').lower() == 'arena':
                    block_tag_lookup[block_key] = ['T1']
                else:
                    block_tag_lookup[block_key] = ['T2']

        # Merge lesson-level overrides with block defaults
        merged_tags = {}

        for (timerange, lesson_type, group_priv), lesson_group in grouped_lessons.items():
            for lesson, client_obj in lesson_group:
                lid = lesson.lesson_id

                # 1. Lesson-level override exists → highest priority
                if lid in lesson_tag_overrides:
                    merged_tags[lid] = [
                        tag for tag, val in lesson_tag_overrides[lid].items() if val
                    ]
                    continue

                # 2. Block-level tags
                block_key = norm_timerange_key(timerange)
                if block_key in block_tag_lookup:
                    merged_tags[lid] = block_tag_lookup[block_key]
                    continue

                # 3. Fallback defaults (Arena → T1, others → T2)
                if (lesson.lesson_type or '').lower() == 'arena':
                    merged_tags[lid] = ['T1']
                else:
                    merged_tags[lid] = ['T2']


        # Build teacher_horse_usage
        teacher_horse_usage = {}
        teacher_rows = db.session.query(TeacherHorse).filter(
            TeacherHorse.date == selected_date
        ).all()

        for th in teacher_rows:
            bk = (th.block_key or "").strip()
            if len(bk) == 8 and bk.isdigit():
                start, end = bk[:4], bk[4:]
                time_slot = f"{start[:2]}:{start[2:]} - {end[:2]}:{end[2:]}"
            else:
                time_slot = bk or "??:??"

            for raw_h in (th.horse1, th.horse2):
                if raw_h:
                    name = to_proper_case(str(raw_h).strip())
                    teacher_horse_usage.setdefault(name, []).append(time_slot)

        # Deduplicate + sort
        for h, usage_times in teacher_horse_usage.items():
            teacher_horse_usage[h] = sorted(set(usage_times))

        teacher_blocks = db.session.query(TeacherBlock).filter_by(date=selected_date_str).all()

        # Build slot_map
        slot_rows = (
            db.session.query(TeacherSlot)
            .filter_by(lesson_date=selected_date)
            .all()
        )
        slot_map = {s.slot_number: s.teacher_name for s in slot_rows}


        return {
            "grouped_lessons": grouped_lessons,
            "horse_list": horse_list,
            "horse_schedule": horse_schedule,
            "client_horse_history": client_horse_history,
            "times": times,
            "teacher_names": teacher_names,
            "block_tag_lookup": block_tag_lookup,
            "invoice_clients": invoice_clients,
            "lesson_rows": lesson_rows,
            "time_lookup": time_lookup,
            "client_lookup": client_lookup,
            "clients": clients,
            "teacher_horse_usage": teacher_horse_usage,
            "teacher_blocks": teacher_blocks,
            "slot_map": slot_map,
            "merged_tags": merged_tags,             
        }


    @app.route('/lesson_scheduler')
    def lesson_scheduler():

        selected_date, selected_date_str = parse_selected_date()

        if not selected_date:
            selected_date = datetime.now(
                ZoneInfo("Australia/Brisbane")
            ).date()

            selected_date_str = selected_date.strftime('%Y-%m-%d')

        ctx = build_lessons_context(
            selected_date,
            selected_date_str
        )

        teacher_blocks = TeacherBlock.query.filter_by(
            date=selected_date_str
        ).all()

        teacher_blocks_json = [
            {
                "id": tb.id,
                "date": tb.date,
                "block_key": tb.block_key,
                "horse": tb.horse,
                "teacher_name": tb.teacher_name,
                "notes": tb.notes
            }
            for tb in teacher_blocks
        ]

        print("LESSON COUNT:", len(ctx["lesson_rows"]))

        for l in ctx["lesson_rows"][:10]:
            print(
                l.lesson_id,
                l.client,
                l.time_frame,
                l.lesson_type
            )

        # Build unique start times only

        scheduler_times = sorted({
            lesson.time_frame.split(" - ")[0].strip()
            for lesson in ctx["lesson_rows"]
            if lesson.time_frame
        })


        print("MERGED TAGS SAMPLE")

        for lesson_id, tags in list(ctx["merged_tags"].items())[:10]:
            print(lesson_id, tags)

        return render_template(
            "lesson_scheduler.html",
            selected_date=selected_date_str,
            teacher_blocks=teacher_blocks_json,
            teacher_names=ctx["teacher_names"],
            lesson_rows=ctx["lesson_rows"],
            merged_tags=ctx["merged_tags"],
            times=scheduler_times
        )

    @app.route('/lessons_by_date', methods=['GET', 'POST'])
    def lessons_by_date():
        db.session.rollback()
        selected_date, selected_date_str = parse_selected_date()

        # If no date was provided, default to Brisbane "today"
        if not selected_date:
            selected_date = datetime.now(ZoneInfo("Australia/Brisbane")).date()
            selected_date_str = selected_date.strftime('%Y-%m-%d')

        # Brisbane weekday
        weekday_int = datetime.now(ZoneInfo("Australia/Brisbane")).weekday()

        # Required for date inputs
        selected_date_iso = selected_date.strftime("%Y-%m-%d")

        # DEBUG
        print("=== DEBUG lessons_by_date ENTRY ===")
        print("method:", request.method)
        print("request.values:", dict(request.values))
        raw = request.values.get('date') or request.values.get('selected_date') or ''
        print("raw date (string):", repr(raw))
        try:
            parsed = datetime.strptime(raw, '%Y-%m-%d').date() if raw else None
            print("parsed date:", parsed, "type:", type(parsed))
        except Exception as e:
            parsed = None
            print("parse error:", e)
        rows = db.session.query(Lesson).filter(Lesson.lesson_date == parsed).limit(5).all() if parsed else []
        print("rows found (count):", len(rows))
        for r in rows:
            print("  sample:", r.lesson_id, getattr(r, 'client', None), getattr(r, 'lesson_date', None))
        print("=== END DEBUG ===")

        # ⭐ BUILD CONTEXT
        ctx = build_lessons_context(selected_date, selected_date_str)

        # Load grid overrides
        overrides = TeacherGridOverride.query.filter_by(
            override_date=selected_date
        ).all()

        grid_overrides = {
            (o.time_label, o.teacher_index): o.state
            for o in overrides
        }

        # Load teacher blocks
        teacher_blocks = TeacherBlock.query.filter_by(date=selected_date_str).all()

        # ⭐ Build clone lookup (your new logic)
        clone_lookup = {}
        for tb in teacher_blocks:
            clone_lookup.setdefault(tb.block_key, []).append({
                "id": tb.id,
                "horse": tb.horse,
                "teacher_name": tb.teacher_name,
                "notes": tb.notes,
                "block_key": tb.block_key
            })

        # Detach ORM objects
        db.session.expunge_all()

        # Normalize dates
        for block in teacher_blocks:
            if isinstance(block.date, str):
                try:
                    block.date = datetime.strptime(block.date, "%Y-%m-%d").date()
                except:
                    block.date = None

        teacher_blocks_json = [
            {
                "id": tb.id,
                "date": tb.date,
                "block_key": tb.block_key,
                "horse": tb.horse,
                "teacher_name": tb.teacher_name,
                "notes": tb.notes
            }
            for tb in teacher_blocks
        ]

        # Unpack context
        grouped_lessons = ctx["grouped_lessons"]
        horse_list = ctx["horse_list"]
        horse_schedule = ctx["horse_schedule"]
        client_horse_history = ctx["client_horse_history"]
        times = ctx["times"]
        teacher_names = ctx["teacher_names"]
        block_tag_lookup = ctx["block_tag_lookup"]
        invoice_clients = ctx["invoice_clients"]
        lesson_rows = ctx["lesson_rows"]
        time_lookup = ctx["time_lookup"]
        client_lookup = ctx["client_lookup"]
        clients = ctx["clients"]
        teacher_horse_usage = ctx["teacher_horse_usage"]
        slot_map = ctx["slot_map"]

        # ⭐ Attach clones to lesson rows (your new logic)
        for lr in lesson_rows:
            start = lr.time_frame.split(" - ")[0].strip()
            block_key = f"{selected_date_str}_{start}_{lr.lesson_id}"
            lr.clones = clone_lookup.get(block_key, [])

        # ⭐ Build lesson_rows_map (your new logic)
        lesson_rows_map = { lr.lesson_id: lr for lr in lesson_rows }

        from datetime import date
        is_processable_day = selected_date <= date.today()

        return render_template(
            'lessons_by_date.html',
            grouped_lessons=grouped_lessons,
            selected_date=selected_date_str,
            selected_date_iso=selected_date_iso,
            weekday_int=weekday_int,
            horse_list=horse_list,
            horse_schedule=horse_schedule,
            teacher_names=teacher_names,
            block_tag_lookup=block_tag_lookup,
            client_horse_history=client_horse_history,
            invoice_clients=invoice_clients,
            clients=clients,
            teacher_times=teacher_times_map(),
            teacher_horse_usage=teacher_horse_usage,
            times=times,
            get_static_teachers=get_static_teachers,
            client_lookup=client_lookup,
            slot_map=slot_map,
            merged_tags=ctx["merged_tags"],
            norm_timerange_key=norm_timerange_key,
            grid_overrides=grid_overrides,
            is_processable_day=is_processable_day,
            lesson_rows_map=lesson_rows_map,
            teacher_blocks=teacher_blocks_json
        )


    def detect_conflicts(riders):
        conflicts = []
        for rider in riders:
            if rider.get("matches") and len(rider["matches"]) >= 1:
                conflicts.append({
                    "rider": rider,
                    "matches": rider["matches"]
                })
        return conflicts


    def create_lesson_row(invite, client_name):
        """
        Creates one Lesson row for a single client using fields from lesson_invites.
        """
        clean_time = invite.time_frame

        lesson = Lesson(
            lesson_date=invite.lesson_date,
            time_frame=clean_time,
            lesson_type=invite.lesson_type,
            group_priv=invite.group_priv,
            price_pl=invite.cost_per_person,
            client=client_name,
            horse=""
        )

        db.session.add(lesson)
        db.session.flush()

        return lesson

    def soft_match_client_for_invite(rider_name: str):
        """
        Soft‑match a rider name to existing clients.
        Returns:
            ("exact", client)
            ("none", None)
            ("ambiguous", [clients])
        """
        if not rider_name:
            return ("none", None)

        name_norm = (rider_name or "").strip().lower()
        compact = name_norm.replace(" ", "").replace("-", "")

        # ---------------------------------------------------------
        # 1. Exact match (case‑insensitive)
        # ---------------------------------------------------------
        exact = db.session.query(Client).filter(
            func.lower(func.trim(Client.full_name)) == name_norm
        ).all()

        if len(exact) == 1:
            return ("exact", exact[0])
        if len(exact) > 1:
            return ("ambiguous", exact)

        # ---------------------------------------------------------
        # 2. Soft match using compact form (SQL LIKE)
        #    Avoid full-table scan by filtering in SQL
        # ---------------------------------------------------------
        like_pattern = f"%{compact}%"

        candidates = db.session.query(Client).filter(
            Client.full_name.isnot(None),
            func.replace(
                func.replace(func.lower(Client.full_name), " ", ""),
                "-", ""
            ).like(like_pattern)
        ).all()

        if not candidates:
            return ("none", None)
        if len(candidates) == 1:
            return ("exact", candidates[0])
        return ("ambiguous", candidates)

    def process_submission(sub):
        """
        Robust replacement for the old process_submission.
        """

        # ---------------------------------------------------------
        # TESTING MODE (set True while developing)
        # ---------------------------------------------------------
        TESTING_MODE = True

        # ---------------------------------------------------------
        # MATCH INVITE FIRST (we need invite.status for guardrail)
        # ---------------------------------------------------------
        invite = match_submission_to_invite(sub)
        if not invite:
            return "No matching invite"

        submission_id = str(sub.id)


        # ---------------------------------------------------------
        # PRODUCTION GUARDRAIL:
        # Only skip if the invite is already completed.
        # ---------------------------------------------------------
        if not TESTING_MODE:
            if invite.status == "completed":
                sub.processed = True
                db.session.commit()
                return f"Invite already completed for submission {submission_id}"
        # In TESTING_MODE, we allow full reprocessing.

        # ---------------------------------------------------------
        # PARSE RIDERS
        # ---------------------------------------------------------
        try:
            riders = parse_jotform_payload(
                sub.raw_payload,
                forced_submission_id=sub.id
            )
        except Exception as e:
            print("RIDER PARSE ERROR:", e)
            return f"Invalid payload: {e}"

        if not riders:
            return "No riders found"

        # ---------------------------------------------------------
        # CONFLICT DETECTION
        # ---------------------------------------------------------
        conflicts = detect_conflicts(riders) if 'detect_conflicts' in globals() else None
        if conflicts:
            session['conflicts'] = conflicts
            session['sub_id_pending_conflict'] = sub.id
            return "conflict"

        # ---------------------------------------------------------
        # PREPARE INVITE MOBILE
        # ---------------------------------------------------------
        def convert_mobile_for_client(m):
            if not m:
                return ""
            digits = re.sub(r'\D+', '', str(m))
            if digits.startswith("61") and len(digits) > 2:
                return "0" + digits[2:]
            return digits

        invite_mobile = convert_mobile_for_client(invite.mobile)

        # ---------------------------------------------------------
        # CREATE / ATTACH LESSONS
        # ---------------------------------------------------------
        created_lessons = []
        errors = []

        clean_time = invite.time_frame

        for rider in riders:
            try:
                # ---------------------------------------------------------
                # STEP 3: Replace placeholder client + update pending lesson
                # ---------------------------------------------------------
                token = rider.get("invite_token")
                invite_for_rider = LessonInvite.query.filter_by(token=token).first()

                if invite_for_rider:
                    # 1. Fetch the pending lesson created at send_invite
                    pending_lesson = Lesson.query.get(invite_for_rider.lesson_id)

                    # 2. Fetch the placeholder client
                    placeholder_client = Client.query.filter_by(full_name=pending_lesson.client).first()

                    # 3. Resolve the REAL client using soft-match logic
                    rider_name = rider.get("full_name") or rider.get("name") or ""
                    match_type, match_data = soft_match_client_for_invite(rider_name)

                    if match_type == "exact":
                        real_client = match_data

                    elif match_type == "none":
                        # Create new client with ONLY name + height/weight
                        real_client = Client(
                            full_name=rider_name,
                            height_cm=rider.get("height_cm"),
                            weight_kg=rider.get("weight_kg"),
                            guardian_name="",
                            mobile="",
                            notes=""
                        )
                        db.session.add(real_client)
                        db.session.flush()

                    else:  # ambiguous
                        sub.needs_client_match = True
                        db.session.commit()
                        return "needs_client_match"

                    # 4. Update the pending lesson with REAL client details
                    pending_lesson.client = real_client.full_name
                    pending_lesson.height_cm = rider.get("height_cm")
                    pending_lesson.weight_kg = rider.get("weight_kg")
                    pending_lesson.horse = ""  # horse not assigned yet
                    pending_lesson.attendance = "Pending"
                    pending_lesson.payment = None

                    # 5. Mark invite as completed for this rider
                    invite_for_rider.status = "completed"

                    # 6. Delete placeholder client
                    db.session.delete(placeholder_client)

                    # 7. Add updated lesson to created list
                    created_lessons.append(pending_lesson)

                    # 8. Continue to next rider (no new lesson created here)
                    continue

                # ---------------------------------------------------------
                # STEP 4: Multi‑rider lesson cloning (rider #2+)
                # ---------------------------------------------------------
                if created_lessons:
                    # This is NOT the first rider — create a cloned lesson row

                    # Resolve client again (soft-match already done above)
                    rider_name = rider.get("full_name") or rider.get("name") or ""
                    match_type, match_data = soft_match_client_for_invite(rider_name)

                    if match_type == "exact":
                        real_client = match_data
                    elif match_type == "none":
                        real_client = Client(
                            full_name=rider_name,
                            height_cm=rider.get("height_cm"),
                            weight_kg=rider.get("weight_kg"),
                            guardian_name="",
                            mobile="",
                            notes=""
                        )
                        db.session.add(real_client)
                        db.session.flush()
                    else:
                        sub.needs_client_match = True
                        db.session.commit()
                        return "needs_client_match"

                    # Clone the first lesson's structure
                    base_lesson = created_lessons[0]

                    new_lesson = Lesson(
                        lesson_date=base_lesson.lesson_date,
                        time_frame=base_lesson.time_frame,
                        lesson_type=base_lesson.lesson_type,
                        group_priv=base_lesson.group_priv,
                        price_pl=base_lesson.price_pl,
                        client=real_client.full_name,
                        height_cm=rider.get("height_cm"),
                        weight_kg=rider.get("weight_kg"),
                        horse="",
                        attendance="Pending",
                        payment=None
                    )

                    db.session.add(new_lesson)
                    db.session.flush()

                    created_lessons.append(new_lesson)
                    continue



            except Exception as e:
                print("RIDER ERROR:", rider, e)   # 👈 add this  
                errors.append(str(e))
                continue

        # ---------------------------------------------------------
        # FINALIZE
        # ---------------------------------------------------------
        if created_lessons:
            # Always link invite to the FIRST lesson created/updated
            first_lesson = created_lessons[0]
            invite.lesson_id = first_lesson.lesson_id

            # Mark invite as completed
            invite.status = "completed"

            # Mark submission as processed
            sub.processed = True

        else:
            # Safety fallback — should never happen now
            sub.processed = True

        try:
            db.session.commit()
        except Exception as e:
            db.session.rollback()
            return f"DB commit failed: {e}"

        if errors:
            return f"Processed {len(created_lessons)} riders into lessons; errors: {len(errors)}"
        return f"Processed {len(created_lessons)} riders into lessons"

    @app.route('/update_lesson_field/<int:lesson_id>', methods=['POST'])
    def update_lesson_field(lesson_id):
        data = request.get_json()
        field = data.get("field")
        new_value = data.get("value")

        lesson = Lesson.query.get(lesson_id)
        if not lesson:
            return "Lesson not found", 404

        old_value = getattr(lesson, field)

        # Update the lesson
        setattr(lesson, field, new_value)

        # Log the change
        log = LessonChangeLog(
            lesson_id=lesson_id,
            field=field,
            old_value=str(old_value),
            new_value=str(new_value),
            changed_by=session.get("username", "system")
        )
        db.session.add(log)

        # Disabled 2026-12-07
        # This route is called by AJAX while editing lesson fields.
        # It was generating multiple payment log entries such as:
        # 1 -> 12 -> 125
        # while users were typing payment amounts.
        #
        # if (
        #     field == "payment" and
        #     float(new_value or 0) > 0 and
        #     float(old_value or 0) != float(new_value or 0)
        # ):
        #     log_payment_received(
        #         lesson.client,
        #         float(new_value)
        #     )

        db.session.commit()

        return "ok"



    @app.route('/update_client_notes/<int:client_id>', methods=['POST'])
    def update_client_notes(client_id):
        data = request.get_json()
        new_value = data.get("value")

        client = Client.query.get(client_id)
        if not client:
            return "Client not found", 404

        old_value = client.notes
        client.notes = new_value

        log = LessonChangeLog(
            lesson_id=None,
            field="client_notes",
            old_value=str(old_value),
            new_value=str(new_value),
            changed_by=session.get("username", "system")
        )
        db.session.add(log)

        db.session.commit()

        return "ok"


    @app.route('/update_lesson_field', methods=['POST'])
    def update_lesson_field_noid():
        data = request.get_json()
        lesson_id = data.get("lesson_id")
        field = data.get("field")
        new_value = data.get("value")

        lesson = Lesson.query.get(lesson_id)
        if not lesson:
            return jsonify(success=False, error="Lesson not found")

        old_value = getattr(lesson, field)

        # Update the lesson
        setattr(lesson, field, new_value)

        # Log the change
        log = LessonChangeLog(
            lesson_id=lesson_id,
            field=field,
            old_value=str(old_value),
            new_value=str(new_value),
            changed_by=session.get("username", "system")
        )
        db.session.add(log)

        db.session.commit()

        return jsonify(success=True)


    @app.route('/client/<int:client_id>/statement')
    def client_statement_pdf(client_id):
        try:
            client = Client.query.get_or_404(client_id)

            start_date_str = request.args.get('start_date')
            end_date_str = request.args.get('end_date')

            start_date = datetime.strptime(start_date_str, '%Y-%m-%d').date()
            end_date = datetime.strptime(end_date_str, '%Y-%m-%d').date()

            lessons = (
                Lesson.query
                .filter(
                    Lesson.client == client.full_name,
                    Lesson.lesson_date >= start_date,
                    Lesson.lesson_date <= end_date
                )
                .order_by(
                    db.func.date(Lesson.lesson_date).asc(),
                    Lesson.lesson_id.asc()
                )
                .all()
            )

            # ---- BUILD ROWS USING TRUE SYSTEM LOGIC ----
            running_balance = None
            rows = []

            for l in lessons:
                price = l.price_pl or 0
                payment = l.payment or 0
                adjust = l.adjust or 0
                att = (l.attendance or '').strip().upper()

                # FIRST LESSON → PRESERVE IMPORTED carry_fwd
                if running_balance is None:
                    carry = l.carry_fwd or 0
                else:
                    carry = running_balance

                # BASE BALANCE
                balance = carry + payment + adjust

                # APPLY CHARGE ONLY IF ATTENDED
                charge = price if att in ['Y', 'N'] else 0
                balance -= charge

                # RUNNING BALANCE
                running_balance = balance

                rows.append({
                    "lesson": l,
                    "payment": payment,
                    "charge": charge,
                    "running_balance": balance
                })

            # ---- SUMMARY TOTALS ----
            lesson_count = len(rows)
            total_payments = sum(r["payment"] for r in rows)
            total_charges = sum(r["charge"] for r in rows)
            final_balance = rows[-1]["running_balance"] if rows else 0

            # GST = 11% of payments
            gst_amount = round(total_payments / 11, 2) if total_payments else 0

            html = render_template(
                'client_statement_pdf.html',
                client=client,
                rows=rows,
                start_date=start_date,
                end_date=end_date,
                lesson_count=lesson_count,
                total_payments=total_payments,
                total_charges=total_charges,
                final_balance=final_balance,
                gst_amount=gst_amount
            )

            pdf = HTML(string=html).write_pdf()
            return send_file(
                io.BytesIO(pdf),
                mimetype='application/pdf',
                download_name=f"{client.full_name}_statement.pdf"
            )

        except Exception as e:
            import traceback, sys
            print(">>> PDF ROUTE ERROR:", e, file=sys.stderr)
            traceback.print_exc()
            raise

    @app.route('/lessons_by_date_pdf')
    def lessons_by_date_pdf():
        db.session.rollback()

        # Parse date from query string
        selected_date, selected_date_str = parse_selected_date()

        if not selected_date:
            selected_date = datetime.now(ZoneInfo("Australia/Brisbane")).date()
            selected_date_str = selected_date.strftime('%Y-%m-%d')

        # Build the SAME context as the HTML route
        ctx = build_lessons_context(selected_date, selected_date_str)

        # Render the SAME template into HTML
        html = render_template(
            'lessons_by_date.html',
            grouped_lessons=ctx["grouped_lessons"],
            selected_date=selected_date_str,
            weekday_int=selected_date.weekday(),
            horse_list=ctx["horse_list"],
            horse_schedule=ctx["horse_schedule"],
            teacher_names=ctx["teacher_names"],
            block_tag_lookup=ctx["block_tag_lookup"],
            client_horse_history=ctx["client_horse_history"],
            invoice_clients=ctx["invoice_clients"],
            clients=ctx["clients"],
            teacher_times=teacher_times_map(),
            teacher_horse_usage=ctx["teacher_horse_usage"],
            times=ctx["times"],
            get_static_teachers=get_static_teachers,
            client_lookup=ctx["client_lookup"],
            slot_map=ctx["slot_map"]
        )

        # Generate PDF
        pdf = weasyprint.HTML(string=html).write_pdf()

        # Return PDF response
        return Response(
            pdf,
            mimetype='application/pdf',
            headers={
                'Content-Disposition': f'inline; filename=lessons_{selected_date_str}.pdf'
            }
        )


    @app.route('/notifications/invite_conflicts')
    def invite_conflicts():
        rows = (
            db.session.query(IncomingSubmission)
            .filter_by(needs_client_match=True, processed=False)
            .order_by(IncomingSubmission.id.asc())
            .all()
        )
        return render_template('invite_conflict_queue.html', rows=rows)


    @app.route('/notifications/invite_conflict/<int:submission_id>/<int:rider_index>', methods=['POST'])
    def finalize_invite_conflict(submission_id, rider_index):
        choice = request.form.get("choice")
        client_id = request.form.get("client_id")

        row = db.session.query(IncomingSubmission).get_or_404(submission_id)

        riders = parse_jotform_payload(
            row.raw_payload,
            forced_submission_id=row.id
        )
        rider = riders[rider_index - 1]


        rider_name = rider.get("full_name") or rider.get("name") or ""

        # ---------------------------------------------------------
        # SAFE FIELD EXTRACTION (required for overwrite + update)
        # ---------------------------------------------------------
        def safe_int(value):
            if value is None:
                return None
            if isinstance(value, int):
                return value
            value = str(value).strip()
            return int(value) if value.isdigit() else None

        def safe_text(value):
            if not value:
                return None
            value = str(value).strip()
            return value if value not in ("", "N/A") else None

        age = safe_int(rider.get("age"))
        disclaimer = safe_int(
            rider.get("disclaimer") or
            rider.get("id") or
            rider.get("disclaimer_number") or
            rider.get("disc_no")
        )
        height_cm = safe_int(rider.get("height_cm"))
        weight_kg = safe_int(rider.get("weight_kg"))
        notes = safe_text(rider.get("notes"))
        guardian = safe_text(rider.get("guardian"))
        mobile = safe_text(rider.get("mobile"))
        email = safe_text(rider.get("email"))



        # ---------------------------------------------------------
        # USE EXISTING (NEVER CREATE DUPLICATES)
        # ---------------------------------------------------------
        if choice == "use_existing" and client_id:
            client = db.session.query(Client).get(int(client_id))
            if not client:
                return "Client not found", 400

        # ---------------------------------------------------------
        # RESOLVE CLIENT BASED ON CHOICE
        # ---------------------------------------------------------
        elif choice == "use_existing" and client_id:
            client = db.session.query(Client).get(int(client_id))


        elif choice == "new":
            client = Client(
                full_name=rider_name,
                height_cm=rider.get("height_cm"),
                weight_kg=rider.get("weight_kg"),
                guardian_name="",
                mobile="",
                notes=""
            )
            db.session.add(client)
            db.session.flush()

        elif choice == "new_same_name":
            base = rider_name
            counter = 2
            while True:
                candidate = f"{base} ({counter})"
                exists = db.session.query(Client).filter_by(full_name=candidate).first()
                if not exists:
                    break
                counter += 1

            client = Client(
                full_name=clean_name(candidate),
                height_cm=rider.get("height_cm"),
                weight_kg=rider.get("weight_kg"),
                guardian_name="",
                mobile="",
                notes=""
            )
            db.session.add(client)
            db.session.flush()

        elif choice == "ignore":
            row.processed = True
            row.ignored = True
            db.session.commit()
            return redirect(url_for('invite_conflicts'))

        else:
            return "Invalid choice", 400

        # ---------------------------------------------------------
        # STORE RESOLVED CLIENT ID ON RIDER OBJECT
        # ---------------------------------------------------------
        rider["resolved_client_id"] = client.client_id

        # ---------------------------------------------------------
        # CHECK IF ALL RIDERS ARE NOW RESOLVED
        # ---------------------------------------------------------
        all_resolved = True
        for r in riders:
            if not r.get("resolved_client_id"):
                all_resolved = False
                break

        if not all_resolved:
            db.session.commit()
            return redirect(url_for('invite_conflicts'))

        # ---------------------------------------------------------
        # ALL RIDERS RESOLVED → CLEAR FLAG AND REPROCESS
        # ---------------------------------------------------------
        row.needs_client_match = False
        db.session.commit()

        return redirect(url_for('process_all_pending'))



    # ---------------- ROUTES ---------------- #

    @app.route('/client/change_name/<int:client_id>', methods=['POST'])
    def change_client_name(client_id):
        new_name = request.form.get('new_name', '').strip()
        if not new_name:
            flash("New name cannot be empty.", "danger")
            return redirect(url_for('client_view', client=client_id))

        client = db.session.query(Client).get(client_id)
        if not client:
            flash("Client not found.", "danger")
            return redirect(url_for('client_view'))

        old_name = client.full_name

        # Update client record
        client.full_name = new_name

        # Update all lessons referencing the old name
        db.session.query(Lesson).filter(
            func.lower(func.trim(Lesson.client)) == func.lower(func.trim(old_name))
        ).update(
            {Lesson.client: new_name},
            synchronize_session=False
        )

        db.session.commit()

        flash(f"Name updated from '{old_name}' to '{new_name}'.", "success")
        return redirect(url_for('client_view', client=client_id))


    @app.route("/waitstaff/pricing")
    def waitstaff_pricing():
        rows = WaitStaffPricing.query.order_by(WaitStaffPricing.guest_count).all()
        return render_template("Waitstaff_pricing.html", rows=rows)


    @app.route("/waitstaff/pricing/edit/<int:id>", methods=["GET", "POST"])
    def waitstaff_pricing_edit(id):
        row = WaitStaffPricing.query.get_or_404(id)

        if request.method == "POST":
            row.guest_count = int(request.form.get("guest_count"))
            row.cost = float(request.form.get("cost"))

            db.session.commit()
            return redirect(url_for("waitstaff_pricing"))

        return render_template("Waitstaff_pricing_edit.html", row=row)



    @app.route("/wedding/dashboard")
    def wedding_dashboard():
        return render_template("Wedding_dashboard.html")


    @app.route("/wedding/pricing")
    def wedding_pricing():
        rows = WeddingPricing.query.order_by(
            WeddingPricing.wedding_type,
            WeddingPricing.guest_min
        ).all()

        return render_template("Wedding_pricing.html", rows=rows)


    @app.route("/wedding/pricing/edit/<int:id>", methods=["GET", "POST"])
    def wedding_pricing_edit(id):
        row = WeddingPricing.query.get_or_404(id)

        if request.method == "POST":
            row.wedding_type = request.form.get("wedding_type")
            row.guest_min = int(request.form.get("guest_min"))
            row.total_price = float(request.form.get("total_price"))

            db.session.commit()
            return redirect(url_for("wedding_pricing"))

        return render_template("Wedding_pricing_edit.html", row=row)

    @app.route("/wedding/config", methods=["GET", "POST"])
    def wedding_config():
        fixed = FixedExpenses.query.get(1)
        formula = FormulaExpenses.query.get(1)

        if request.method == "POST":
            # Fixed expenses
            fixed.cold_room = float(request.form.get("cold_room") or 0)
            fixed.cold_room_gst = bool(request.form.get("cold_room_gst"))

            fixed.water = float(request.form.get("water") or 0)
            fixed.water_gst = bool(request.form.get("water_gst"))

            fixed.electricity = float(request.form.get("electricity") or 0)
            fixed.electricity_gst = bool(request.form.get("electricity_gst"))

            fixed.gas = float(request.form.get("gas") or 0)
            fixed.gas_gst = bool(request.form.get("gas_gst"))

            fixed.waste = float(request.form.get("waste") or 0)
            fixed.waste_gst = bool(request.form.get("waste_gst"))

            fixed.advertising = float(request.form.get("advertising") or 0)
            fixed.advertising_gst = bool(request.form.get("advertising_gst"))

            fixed.marq_maint = float(request.form.get("marq_maint") or 0)
            fixed.marq_maint_gst = bool(request.form.get("marq_maint_gst"))

            fixed.essentials = float(request.form.get("essentials") or 0)
            fixed.essentials_gst = bool(request.form.get("essentials_gst"))

            fixed.insurance = float(request.form.get("insurance") or 0)
            fixed.insurance_gst = bool(request.form.get("insurance_gst"))

            fixed.rates = float(request.form.get("rates") or 0)
            fixed.rates_gst = bool(request.form.get("rates_gst"))

            fixed.admin = float(request.form.get("admin") or 0)
            fixed.admin_gst = bool(request.form.get("admin_gst"))

            fixed.clean_setup = float(request.form.get("clean_setup") or 0)
            fixed.clean_setup_gst = bool(request.form.get("clean_setup_gst"))

            fixed.morning_setup = float(request.form.get("morning_setup") or 0)
            fixed.morning_setup_gst = bool(request.form.get("morning_setup_gst"))

            fixed.mowing = float(request.form.get("mowing") or 0)
            fixed.mowing_gst = bool(request.form.get("mowing_gst"))

            fixed.kitchen_hand = float(request.form.get("kitchen_hand") or 0)
            fixed.kitchen_hand_gst = bool(request.form.get("kitchen_hand_gst"))

            fixed.bar_staff = Decimal(request.form.get("bar_staff") or 0)
            fixed.bar_staff_gst = "bar_staff_gst" in request.form
 
            fixed.wedding_coordinator = Decimal(request.form.get("wedding_coordinator") or 0)
            fixed.wedding_coordinator_gst = "wedding_coordinator_gst" in request.form

            fixed.max = Decimal(request.form.get("max") or 0)
            fixed.max_gst = "max_gst" in request.form

            fixed.stephen = Decimal(request.form.get("stephen") or 0)
            fixed.stephen_gst = "stephen_gst" in request.form

            # Formula expenses
            formula.drinks_per_head = float(request.form.get("drinks_per_head") or 6)
            formula.decorator_per_head = float(request.form.get("decorator_per_head") or 14.50)

            formula.caterer_ad_under_60 = float(request.form.get("caterer_ad_under_60") or 62)
            formula.caterer_ad_over_60 = float(request.form.get("caterer_ad_over_60") or 455.50)

            formula.caterer_ea_under_60 = float(request.form.get("caterer_ea_under_60") or 72.50)
            formula.caterer_ea_over_60 = float(request.form.get("caterer_ea_over_60") or 68.25)

            formula.caterer_raj = float(request.form.get("caterer_raj") or 44)

            db.session.commit()
            return redirect(url_for("wedding_config"))

        return render_template("Wedding_config.html", fixed=fixed, formula=formula)


    @app.route("/wedding/pl/setup/save", methods=["POST"])
    def wedding_pl_setup_save():
        data = request.form.to_dict()

        db.session.add(WeddingExpensesTemplate(**data))
        db.session.commit()

        return redirect("/wedding/pl/setup")


    @app.route("/wedding/pl/summary")
    def wedding_pl_summary():

        fixed = FixedExpenses.query.get(1)
        formula = FormulaExpenses.query.get(1)

        # Guest tiers
        tiers = (
            db.session.query(WeddingPricing.guest_min)
            .distinct()
            .order_by(WeddingPricing.guest_min)
            .all()
        )
        guest_counts = [t[0] for t in tiers]

        def calc_net(amount, gst_flag=True):
            if amount is None:
                amount = 0
            amount = float(amount)
            if gst_flag:
                return amount - (amount / 11)
            return amount

        def build_scenario(wt, gc):

            # Drinks (GST inclusive)
            drinks = gc * formula.drinks_per_head
            drinks_net = calc_net(drinks, True)

            # Decorator (GST inclusive)
            decorator = gc * formula.decorator_per_head
            decorator_net = calc_net(decorator, True)


            # Caterer (GST inclusive)
            if wt == "AD":
                if gc <= 60:
                    caterer = gc * 62.00
                else:
                    caterer = (60 * 62.00) + ((gc - 60) * 55.50)

            elif wt == "EA":
                if gc <= 60:
                    caterer = gc * 72.50
                else:
                    caterer = (60 * 72.50) + ((gc - 60) * 68.25)

            elif wt == "RAJ":
                caterer = gc * formula.caterer_raj

            caterer_net = calc_net(caterer, True)

            # Waitstaff (GST-free)
            ws = WaitStaffPricing.query.filter_by(guest_count=gc).first()
            waitstaff_net = float(ws.cost) if ws else 0.0


            # Fixed expenses (GST flags)
            fixed_items = [
                ("cold_room", fixed.cold_room, fixed.cold_room_gst),
                ("water", fixed.water, fixed.water_gst),
                ("electricity", fixed.electricity, fixed.electricity_gst),
                ("gas", fixed.gas, fixed.gas_gst),
                ("waste", fixed.waste, fixed.waste_gst),
                ("advertising", fixed.advertising, fixed.advertising_gst),
                ("marq_maint", fixed.marq_maint, fixed.marq_maint_gst),
                ("essentials", fixed.essentials, fixed.essentials_gst),
                ("insurance", fixed.insurance, fixed.insurance_gst),
                ("rates", fixed.rates, fixed.rates_gst),
                ("admin", fixed.admin, fixed.admin_gst),
                ("clean_setup", fixed.clean_setup, fixed.clean_setup_gst),
                ("morning_setup", fixed.morning_setup, fixed.morning_setup_gst),
                ("mowing", fixed.mowing, fixed.mowing_gst),
                ("kitchen_hand", fixed.kitchen_hand, fixed.kitchen_hand_gst),
                ("max", fixed.max, fixed.max_gst),
                ("stephen", fixed.stephen, fixed.stephen_gst),
                ("bar_staff", fixed.bar_staff, fixed.bar_staff_gst),
                ("wedding_coordinator", fixed.wedding_coordinator, fixed.wedding_coordinator_gst),
            ]

            fixed_net = 0.0
            for name, amount, gst_flag in fixed_items:
                fixed_net += calc_net(amount, gst_flag)

            # Total net expenses
            total_net_expenses = (
                drinks_net +
                decorator_net +
                caterer_net +
                waitstaff_net +
                fixed_net
            )

            # Income lookup (correct tier)
            pricing = WeddingPricing.query.filter(
                WeddingPricing.wedding_type == wt,
                WeddingPricing.guest_min <= gc,
                WeddingPricing.guest_max >= gc
            ).first()

            income = float(pricing.total_price) if pricing else 0.0
            net_income = calc_net(income, True)

            # Net profit
            net_profit = net_income - total_net_expenses

            # Breakdown for hover tooltip
            breakdown_text = (
                f"Drinks (net): ${drinks_net:.2f}\n"
                f"Decorator (net): ${decorator_net:.2f}\n"
                f"Caterer (net): ${caterer_net:.2f}\n"
                f"Waitstaff (net): ${waitstaff_net:.2f}\n"
                f"Fixed (net): ${fixed_net:.2f}\n"
                f"-------------------------\n"
                f"Total Net Expenses: ${total_net_expenses:.2f}"
            )

            return net_income, total_net_expenses, net_profit, breakdown_text

        # Build rows for template
        rows = []
        for gc in guest_counts:

            ad_income, ad_expenses, ad_profit, ad_breakdown = build_scenario("AD", gc)
            ea_income, ea_expenses, ea_profit, ea_breakdown = build_scenario("EA", gc)
            raj_income, raj_expenses, raj_profit, raj_breakdown = build_scenario("RAJ", gc)

            rows.append({
                "guests": gc,

                "ad_income": ad_income,
                "ea_income": ea_income,
                "raj_income": raj_income,

                "ad_expenses": ad_expenses,
                "ea_expenses": ea_expenses,
                "raj_expenses": raj_expenses,

                "ad_profit": ad_profit,
                "ea_profit": ea_profit,
                "raj_profit": raj_profit,

                "ad_breakdown": ad_breakdown,
                "ea_breakdown": ea_breakdown,
                "raj_breakdown": raj_breakdown,
            })

        return render_template("Wedding_PL_summary.html", rows=rows)


    @app.route("/wedding/pl/setup")
    def wedding_pl_setup():
        return render_template("Wedding_PL_setup.html")

    @app.route("/wedding/pl/input", methods=["GET", "POST"])
    def wedding_pl_input():
        if request.method == "POST":
            wedding_type = request.form.get("wedding_type")
            guest_count = request.form.get("guest_count")
            return redirect(f"/wedding/pl/view?type={wedding_type}&guests={guest_count}")

        return render_template("wedding_pl_input.html")



    @app.route("/export_clients_xlsx")
    @login_required
    @role_required("admin")
    def export_clients_xlsx():
        from openpyxl import Workbook
        from flask import send_file
        import io

        # Correct model: Client (not Clients)
        clients = Client.query.order_by(Client.full_name.asc()).all()

        wb = Workbook()
        ws = wb.active
        ws.title = "Clients"

        ws["A1"] = "Client"
        ws["B1"] = "Disclaimer Number"

        row = 2
        for c in clients:
            ws[f"A{row}"] = c.full_name
            ws[f"B{row}"] = c.disclaimer
            row += 1

        output = io.BytesIO()
        wb.save(output)
        output.seek(0)

        return send_file(
            output,
            as_attachment=True,
            download_name="clients_alpha.xlsx",
            mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

    @app.route('/client_history/<client_name>')
    def client_history(client_name):

        today = datetime.now(ZoneInfo("Australia/Brisbane")).date()

        rows = (
            db.session.query(Lesson)
            .filter(
                Lesson.client == client_name,
                Lesson.lesson_date < today
            )
            .order_by(Lesson.lesson_date.desc(), Lesson.lesson_id.desc())
            .limit(50)   # fetch more so we can extract 10 unique
            .all()
        )

        # Extract horse names, strip blanks
        horses = [(r.horse or "").strip() for r in rows]
        clean = [h for h in horses if h]

        # Preserve order but remove duplicates
        unique = []
        seen = set()
        for h in clean:
            if h not in seen:
                unique.append(h)
                seen.add(h)

        # Limit to last 10 unique
        result = unique[:10]

        return jsonify(result)
    
    @app.route('/send_invite', methods=['POST'])
    def send_invite():
        print("DEBUG AUTH:", os.getenv("CLICKSEND_USERNAME"), os.getenv("CLICKSEND_API_KEY"))
        print("SMS INVITE POST:", dict(request.form))
        # ------------------------------
        # 1. Extract posted fields
        # ------------------------------
        lesson_date_str = (
            request.form.get("invite_date")
            or request.form.get("lesson_date")
            or request.form.get("date")
        )

        invite_time_frame = (request.form.get("invite_time_frame") or "").strip()
        invite_lesson_type = (
            request.form.get("invite_lesson_type")
            or request.form.get("lesson_type")
            or ""
        ).strip()

        invite_group_priv = (
            request.form.get("invite_group_priv")
            or request.form.get("group_priv")
            or ""
        ).strip()

        mobile_raw = (
            request.form.get("invite_mobile")
            or request.form.get("mobile")
            or request.form.get("client_phone")
            or ""
        )

        riders_requested_raw = (
            request.form.get("invite_riders")
            or request.form.get("riders_requested")
            or "1"
        )

        cost_per_person_raw = (
            request.form.get("invite_cost")
            or request.form.get("cost_per_person")
            or "0"
        )

        teacher_id_raw = request.form.get("invite_teacher_id")
        try:
            teacher_id = int(teacher_id_raw)
        except:
            teacher_id = None

        # Canonical time frame
        lesson_time_str = invite_time_frame

        # ------------------------------
        # 2. Validate required fields
        # ------------------------------
        digits = re.sub(r'\D+', '', mobile_raw or "")
        if digits.startswith("0"):
            digits = digits[1:]
        mobile_clean = "+61" + digits if digits else ""

        if not lesson_date_str or not lesson_time_str or not mobile_clean:
            flash("Missing lesson date, time, or mobile number for invite.", "danger")
            return redirect(url_for('lessons_by_date', date=lesson_date_str or date.today().isoformat()))

        try:
            riders_requested = int(riders_requested_raw)
        except:
            riders_requested = 1

        try:
            cost_per_person = float(cost_per_person_raw)
        except:
            cost_per_person = 0.0

        # ------------------------------
        # 3. Generate token
        # ------------------------------
        token = generate_invite_token(lesson_date_str, lesson_time_str)

        # ------------------------------
        # 4. CREATE PLACEHOLDER CLIENT
        # ------------------------------
        placeholder_client = Client(
            full_name=f"[Pending {token}]",
            mobile=mobile_clean,
            notes="Pending SMS invite"
        )
        db.session.add(placeholder_client)
        db.session.flush()

        # ------------------------------
        # 5. CREATE PENDING LESSON
        # ------------------------------
        lesson = Lesson(
            lesson_date=datetime.strptime(lesson_date_str, "%Y-%m-%d").date(),
            time_frame=lesson_time_str,
            lesson_type=invite_lesson_type,
            group_priv=invite_group_priv,
            price_pl=cost_per_person,
            client=placeholder_client.full_name,
            horse=""
        )
        db.session.add(lesson)
        db.session.flush()

        # ------------------------------
        # 6. CREATE LESSON INVITE
        # ------------------------------
        invite = LessonInvite(
            lesson_id=lesson.lesson_id,
            token=token,
            mobile=mobile_clean,
            riders_requested=riders_requested,
            cost_per_person=cost_per_person,
            time_frame=lesson_time_str,
            lesson_type=invite_lesson_type,
            group_priv=invite_group_priv,
            status="awaiting_form",
            lesson_date=datetime.strptime(lesson_date_str, "%Y-%m-%d").date()
        )

        db.session.add(invite)
        db.session.commit()

        # ------------------------------
        # 7. Build SMS + send
        # ------------------------------
        base_url = "https://form.jotform.com/253599154628066"
        params = urlencode({
            "i_t": token,
            "r_r": riders_requested
        })
        jotform_url = f"{base_url}?{params}"

        from dateutil import parser
        try:
            date_obj = parser.parse(lesson_date_str)
            formatted_date = date_obj.strftime("%-d %b")
        except:
            formatted_date = lesson_date_str

        m = re.search(r'(\d{1,2}:\d{2})', lesson_time_str or "")
        start_24 = m.group(1) if m else lesson_time_str.split("-")[0].strip()

        try:
            t_obj = datetime.strptime(start_24, "%H:%M")
            hour_12 = t_obj.strftime("%I").lstrip("0")
            minute = t_obj.strftime("%M")
            ampm = t_obj.strftime("%p").lower()
            start_pretty = f"{hour_12}.{minute}{ampm}"
        except:
            start_pretty = start_24

        rider_word = "rider" if riders_requested == 1 else "riders"

        sms_text = (
            f"Hi! Please confirm your lesson on {formatted_date} at {start_pretty}. "
            f"{riders_requested} {rider_word}, ${cost_per_person:.0f} ea. "
            f"{jotform_url}"
        )

        sender = app.config.get("EQUESTRIAN_SENDER", "")

        ok = send_sms_clicksend(mobile_clean, sms_text, sender)
        flash("SMS invite sent successfully." if ok else "Failed to send SMS invite.", 
              "success" if ok else "danger")

        return redirect(url_for('lessons_by_date', date=lesson_date_str))



    # ---------------- ROUTES ---------------- #

    @app.route('/delete_client', methods=['POST'])
    def delete_client():
        client_id = request.form.get('client_id')
        client = Client.query.get(client_id)

        if client:
            db.session.delete(client)
            db.session.commit()

        return redirect(url_for('client_view'))


    @app.post("/save_booking")
    def save_booking():
        data = request.get_json()

        booking_type = data.get("booking_type")

        if booking_type == "existing":
            return handle_existing_client(data)

        if booking_type == "new":
            return handle_new_client(data)

        return jsonify(success=False, error="Invalid booking type")





    @app.route("/gift_vouchers")
    def gift_vouchers():
        from models import GiftVoucherSubmission

        unprocessed = GiftVoucherSubmission.query.filter_by(ignored=False, processed=False).order_by(GiftVoucherSubmission.created_at.desc()).all()
        processed = GiftVoucherSubmission.query.filter_by(processed=True).order_by(GiftVoucherSubmission.processed_at.desc()).all()
        ignored = GiftVoucherSubmission.query.filter_by(ignored=True).order_by(GiftVoucherSubmission.created_at.desc()).all()

        return render_template(
            "gift_vouchers.html",
            unprocessed=unprocessed,
            processed=processed,
            ignored=ignored
        )



    @app.route("/gift_voucher_ignore/<int:id>")
    def gift_voucher_ignore(id):
        from models import GiftVoucherSubmission

        v = GiftVoucherSubmission.query.get_or_404(id)
        v.ignored = True
        db.session.commit()

        flash("Voucher marked as ignored.", "warning")
        return redirect(url_for("gift_vouchers"))


    @app.route("/gift_voucher_unignore/<int:id>")
    def gift_voucher_unignore(id):
        from models import GiftVoucherSubmission

        v = GiftVoucherSubmission.query.get_or_404(id)
        v.ignored = False
        db.session.commit()

        flash("Voucher unignored.", "success")
        return redirect(url_for("gift_vouchers"))

    @app.route("/gift_voucher_process/<int:id>")
    def gift_voucher_process(id):
        from datetime import datetime, date
        from models import GiftVoucherSubmission, Client, Lesson

        v = GiftVoucherSubmission.query.get_or_404(id)

        # Already processed?
        if v.processed:
            flash("This voucher has already been processed.", "info")
            return redirect(url_for("gift_vouchers"))

        # 1. Find or create client (recipient)
        client = Client.query.filter_by(full_name=v.recipient_name).first()
        if not client:
            client = Client(full_name=v.recipient_name)
            db.session.add(client)
            db.session.commit()

        # Convert "$170" → 170.0
        amount = float(v.amount_payable.replace("$", "").strip())

        # 2. Create the Voucher CR lesson entry
        lesson = Lesson(
            lesson_date=date.today(),
            time_frame="",
            block_key="",
            client=v.recipient_name,
            horse="",
            adjust=0,
            carry_fwd=0,
            payment=amount,      # voucher credit
            price_pl=0,          # NOT a lesson price
            attendance="",
            balance=0,
            lesson_notes="",
            lesson_type="Voucher CR",
            group_priv="",
            blockends=None,
            lesson_no=None,
            freq="S",
            voucher_number=v.voucher_number
        )

        db.session.add(lesson)

        # 3. Mark submission processed
        v.processed = True
        v.processed_at = datetime.now()

        db.session.commit()

        flash("Gift voucher processed and credit added.", "success")
        return redirect(url_for("gift_vouchers"))


    @app.route("/gift_voucher_view/<int:id>")
    def gift_voucher_view(id):
        from models import GiftVoucherSubmission

        v = GiftVoucherSubmission.query.get_or_404(id)
        return render_template("gift_voucher_view.html", v=v)




    @app.route('/wedding/sms', methods=['GET'])
    def wedding_sms():
        return render_template('wedding_sms.html')

    @app.route("/purge_jotform_invites")
    def purge_jotform_invites():
        import requests

        API_KEY = os.getenv("JOTFORM_API_KEY", "")
        FORM_ID = "253599154628066"

        # Fetch all submissions
        url = (
            f"https://api.jotform.com/form/{FORM_ID}/submissions"
            f"?apiKey={API_KEY}&orderby=created_at&direction=DESC&limit=1000"
        )
        data = requests.get(url).json()
        subs = data.get("content", [])

        count = 0
        for s in subs:
            sid = s.get("id")
            if sid:
                del_url = f"https://api.jotform.com/submission/{sid}?apiKey={API_KEY}"
                requests.delete(del_url)
                count += 1

        return f"Deleted {count} JotForm submissions."


    @app.route('/u/<code>')
    def short_redirect(code):
        if code in short_links:
            return redirect(short_links[code])
        return "Invalid or expired link", 404


    @app.route('/debug', methods=['GET', 'POST'])
    def debug_page():
        selected_client = request.args.get('client') or request.form.get('client')

        # Query all clients
        q = db.session.query(Client).order_by(Client.full_name.asc()).all()

        clients = []
        for row in q:
            if isinstance(row, (list, tuple)):
                v = row[0]
            else:
                v = getattr(row, 'full_name', None) if hasattr(row, 'full_name') else str(row)

            if v:
                v = str(v).strip()
                if v:
                    clients.append(v)

        # Deduplicate
        seen = set()
        clients = [c for c in clients if not (c in seen or seen.add(c))]

        print("DEBUG clients payload (count):", len(clients), "sample:", clients[:50])

        return render_template('debug.html', clients=clients, selected_client=selected_client)


    # ================================================================
    # =======================  DISCLAIMER ROUTES  =====================
    # ================================================================


    @app.route('/notifications')
    def notifications():
        """
        Fast notifications listing:
        - Limits rows rendered (prevents timeouts)
        - Parses payload in LIGHT mode (no matching)
        """
        page = request.args.get("page", default=1, type=int)
        per_page = request.args.get("per_page", default=50, type=int)
        per_page = max(10, min(per_page, 200))  # clamp

        rows = (
            db.session.query(IncomingSubmission)
            .filter_by(processed=False, ignored=False)
            .order_by(IncomingSubmission.received_at.desc())
            .offset((page - 1) * per_page)
            .limit(per_page)
            .all()
        )

        for r in rows:
            try:
                parsed = parse_jotform_payload(
                    r.raw_payload,
                    forced_submission_id=r.id,
                    mode="light"
                )

                riders = parsed["riders"]
                names = [rider.get("name") for rider in riders if rider.get("name")]

                r.display_names = ", ".join(names) if names else "(no riders)"

            except Exception as e:
                print("ERROR extracting names:", e)
                r.display_names = "(unknown)"

        return render_template(
            'disclaimers/notifications.html',
            rows=rows,
            page=page,
            per_page=per_page
        )
        
    @app.route('/notifications/fetch')
    def fetch_jotform_submissions():
        print("🔥 FETCH ROUTE EXECUTED 🔥")
        import requests
        import json
        import hashlib
        from datetime import datetime, timedelta
        from sqlalchemy.exc import IntegrityError

        API_KEY = os.getenv("JOTFORM_API_KEY", "")
        FORM_ID = "211021514885045"   # Disclaimer & Indemnity form

        # ---------------------------------------------------------
        # 0. LOAD GLOBAL MAX DISCLAIMER NUMBER
        # ---------------------------------------------------------
        state = DisclaimerState.query.first()
        if not state:
            state = DisclaimerState(max_disclaimer_number=0)
            db.session.add(state)
            db.session.commit()

        current_max_disclaimer = state.max_disclaimer_number or 0

        # ---------------------------------------------------------
        # 1. DYNAMIC CUTOFF — ignore anything older than 30 days
        # ---------------------------------------------------------
        CUTOFF = datetime.utcnow() - timedelta(days=30)

        # ---------------------------------------------------------
        # 2. FETCH ALL SUBMISSIONS FROM JOTFORM
        # ---------------------------------------------------------
        submissions = []
        offset = 0
        limit = 1000

        while True:
            url = (
                f"https://api.jotform.com/form/{FORM_ID}/submissions"
                f"?apiKey={API_KEY}&offset={offset}&limit={limit}"
                f"&filter[id][gt]={current_max_disclaimer}"
            )
            r = requests.get(url)
            if r.status_code != 200:
                print("ERROR: JotForm API failed:", r.text)
                break

            page = r.json().get("content", [])
            if not page:
                break

            submissions.extend(page)
            offset += limit

        print(f"Fetched {len(submissions)} submissions from JotForm.")

        inserted = 0
        new_global_max = current_max_disclaimer

        # ---------------------------------------------------------
        # 3. PROCESS EACH SUBMISSION
        # ---------------------------------------------------------
        for sub in submissions:
            submission_id = str(sub.get("id"))

            # PRIMARY DEDUPE — submission_id
            existing = IncomingSubmission.query.filter_by(
                submission_id=submission_id
            ).first()

            if existing:
                # 🚫 If already processed or ignored, DO NOT TOUCH IT
                if existing.processed or existing.ignored:
                    print("SKIP: already processed/ignored", submission_id)
                    continue

                # 🚫 If it exists but is pending, DO NOT re-insert or reset
                print("SKIP: already exists (pending)", submission_id)
                continue

            # EXTRACT DISCLAIMER NUMBERS
            answers = sub.get("answers", {}) or {}
            disclaimer_numbers = []

            for key, val in answers.items():
                text = (val.get("text") or "").lower()
                if "disclaimer" in text:
                    ans = val.get("answer")
                    if isinstance(ans, list):
                        disclaimer_numbers.extend(ans)
                    elif ans is not None:
                        disclaimer_numbers.append(ans)

            numeric_disclaimers = []
            for dn in disclaimer_numbers:
                try:
                    numeric_disclaimers.append(int(str(dn).strip()))
                except:
                    pass

            max_in_submission = max(numeric_disclaimers) if numeric_disclaimers else None

            # IGNORE OLD DISCLAIMER NUMBERS
            if max_in_submission is not None:
                if max_in_submission <= current_max_disclaimer:
                    print("SKIP: disclaimer too old", max_in_submission)
                    continue
                if max_in_submission > new_global_max:
                    new_global_max = max_in_submission

            # TIMESTAMP HANDLING
            submission_created = sub.get("created_at") or sub.get("updated_at")
            try:
                if submission_created:
                    submission_dt = datetime.fromisoformat(
                        submission_created.replace("Z", "")
                    )
                else:
                    submission_dt = datetime.utcnow()
            except:
                submission_dt = datetime.utcnow()

            # CUTOFF CHECK
            if submission_dt < CUTOFF:
                continue

            # SECONDARY DEDUPE — HASH
            payload_str = json.dumps(sub, sort_keys=True)
            payload_hash = hashlib.sha256(payload_str.encode()).hexdigest()

            hash_exists = IncomingSubmission.query.filter_by(
                unique_hash=payload_hash
            ).first()
            if hash_exists:
                print("SKIP: hash exists", payload_hash)
                continue

            # -----------------------------------------------------
            # DISPLAY NAMES FOR NOTIFICATIONS LIST
            # -----------------------------------------------------
            try:
                parsed = parse_jotform_payload(
                    sub,
                    forced_submission_id=submission_id,
                    mode="light"
                )

                riders = parsed["riders"]

                names = [r.get("name") for r in riders if r.get("name")]

                display_names = ", ".join(names) if names else "(no riders)"

            except Exception as e:
                print("ERROR parsing names for display:", e)
                display_names = "(unknown)"

            # -----------------------------------------------------
            # INSERT NEW ROW (SAFE)
            # -----------------------------------------------------
            row = IncomingSubmission(
                submission_id=submission_id,
                form_id=FORM_ID,
                raw_payload=sub,
                processed=False,
                unique_hash=payload_hash,
                received_at=submission_dt,
                jotform_id=submission_id,
                display_names=display_names,
                universal_disclaimer=max_in_submission
            )

            try:
                db.session.add(row)
                db.session.commit()
                inserted += 1
            except IntegrityError:
                db.session.rollback()
                continue

        # ---------------------------------------------------------
        # 4. UPDATE GLOBAL MAX DISCLAIMER NUMBER
        # ---------------------------------------------------------
        if new_global_max > current_max_disclaimer:
            state.max_disclaimer_number = new_global_max
            db.session.commit()
            print(f"Updated max disclaimer number to {new_global_max}")

        print(f"Inserted {inserted} new submissions.")

        return redirect(url_for('notifications'))

    @app.route('/notifications/conflict/<int:submission_id>/<int:rider_index>', methods=['GET'])
    def resolve_conflict(submission_id, rider_index):

        from services.disclaimers.engine import build_conflict_context

        row = IncomingSubmission.query.get_or_404(submission_id)

        ctx = build_conflict_context(row, rider_index)
        if not ctx:
            abort(404)

        return render_template(
            'disclaimers/resolve_conflict.html',
            submission=row,
            rider_index=rider_index,
            rider=ctx["rider"],
            guardian=ctx["guardian"],
            mobile=ctx["mobile"],
            email=ctx["email"],
            disclaimer=ctx["disclaimer"],
            matches=ctx["matches"],
            invite_mode=False
        )


    @app.route('/notifications/<int:webhook_id>', methods=['GET', 'POST'])
    def finalize_notification(webhook_id):

        row = IncomingSubmission.query.get_or_404(webhook_id)

        redirect_url = finalize_submission(row)
        return redirect(redirect_url)


    @app.route('/notifications/process_all')
    def process_all_pending():

        from services.disclaimers.engine import process_all_fastpath

        redirect_url = process_all_fastpath()
        return redirect(redirect_url)


    @app.route('/notifications/conflict/<int:submission_id>/<int:rider_index>', methods=['POST'])
    def finalize_conflict(submission_id, rider_index):

        from services.disclaimers.engine import process_conflict_resolution

        choice = (request.form.get("choice") or "").strip().lower()
        client_id = request.form.get("client_id")

        row = IncomingSubmission.query.get_or_404(submission_id)

        redirect_url = process_conflict_resolution(row, rider_index, choice, client_id)
        if not redirect_url:
            abort(404)

        return redirect(redirect_url)


    # ================================================================
    # =======================  COURSE PDF ROUTES  =====================
    # ================================================================

    @app.route('/generate_course_pdfs/<course_code>')
    def generate_course_pdfs(course_code):
        import subprocess, sys

        cmd = [
            sys.executable,
            "/home/ec2-user/CherbonApp/generate_course_pdfs_cli.py",
            course_code
        ]

        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode != 0:
            return {"error": result.stderr}, 500

        lines = [line for line in result.stdout.splitlines() if line.strip()]
        if not lines or lines[0] != "OK":
            return {"error": "PDF generation failed"}, 500

        generated = [
            "/static/pdfs/" + os.path.basename(path)
            for path in lines[1:]
        ]
        return {"generated": generated}

    @app.route('/generate_all_course_pdfs')
    def generate_all_course_pdfs():
        import subprocess, sys, os

        # 1. Get all course codes from CourseReference
        course_refs = db.session.query(CourseReference).all()
        course_codes = [c.course_code for c in course_refs]

        total_pdfs = 0
        total_courses = 0
        all_generated = []

        for code in course_codes:
            total_courses += 1

            cmd = [
                sys.executable,
                "/home/ec2-user/CherbonApp/generate_course_pdfs_cli.py",
                code
            ]

            result = subprocess.run(cmd, capture_output=True, text=True)

            if result.returncode != 0:
                # Skip failed course but continue
                continue

            lines = [line for line in result.stdout.splitlines() if line.strip()]
            if not lines or lines[0] != "OK":
                continue

            # Convert CLI paths → static paths
            generated = [
                "/static/pdfs/" + os.path.basename(path)
                for path in lines[1:]
            ]

            total_pdfs += len(generated)
            all_generated.extend(generated)

        return {
            "status": "OK",
            "total_courses": total_courses,
            "total_pdfs": total_pdfs,
            "generated": all_generated
        }


    @app.route("/delete_pdfs_term", methods=["POST"])
    def delete_pdfs_term():
        import os
        from models import CourseFormSubmission

        term_year = int(request.form.get("term_year"))
        term_number = int(request.form.get("term_number"))

        pdf_dir = os.path.join(app.static_folder, "pdfs")
        deleted = []

        # Find all submissions for that term/year
        submissions = CourseFormSubmission.query.filter_by(
            term_year=term_year,
            term_number=term_number
        ).all()

        # Delete PDFs matching submission IDs
        for sub in submissions:
            prefix = f"{sub.current_course}_{sub.id}.pdf"
            full_path = os.path.join(pdf_dir, prefix)

            if os.path.exists(full_path):
                os.remove(full_path)
                deleted.append(prefix)

        return render_template(
            "pdf_delete_result.html",
            deleted=deleted,
            course_code=f"Term {term_number} {term_year}"
        )


    @app.route("/pdf_browser")
    def pdf_browser():
        import os
        from flask import request
        from models import CourseFormSubmission, Client
        from sqlalchemy import func

        search_query = request.args.get("search", "").strip().lower()

        pdf_dir = os.path.join(app.static_folder, "pdfs")
        files = sorted(os.listdir(pdf_dir))

        pdfs = [f for f in files if f.lower().endswith(".pdf")]

        grouped = {}

        for pdf in pdfs:
            parts = pdf.replace(".pdf", "").split("_")
            if len(parts) != 2:
                continue

            course_code = parts[0]
            submission_id = parts[1]

            sub = CourseFormSubmission.query.get(int(submission_id))

            rider_name = "Unknown"

            if sub:
                clean = sub.rider_name.strip().lower()
                client = Client.query.filter(func.lower(Client.full_name) == clean).first()
                if client:
                    rider_name = client.full_name

            # Apply search filter
            if search_query and search_query not in rider_name.lower():
                continue

            grouped.setdefault(course_code, []).append({
                "filename": pdf,
                "rider": rider_name
            })

        return render_template("pdf_browser.html", grouped=grouped, search_query=search_query)

    @app.route("/delete_pdfs_older", methods=["POST"])
    def delete_pdfs_older():
        import os
        from flask import request
        from models import CourseFormSubmission

        cutoff_year = int(request.form.get("cutoff_year"))
        cutoff_term = int(request.form.get("cutoff_term"))

        pdf_dir = os.path.join(app.static_folder, "pdfs")
        deleted = []

        # Find all submissions older than cutoff
        submissions = CourseFormSubmission.query.all()

        for sub in submissions:
            if (sub.term_year < cutoff_year) or (
                sub.term_year == cutoff_year and sub.term_number < cutoff_term
            ):
                filename = f"{sub.current_course}_{sub.id}.pdf"
                full_path = os.path.join(pdf_dir, filename)

                if os.path.exists(full_path):
                    os.remove(full_path)
                    deleted.append(filename)

        return render_template(
            "pdf_delete_result.html",
            deleted=deleted,
            course_code=f"Older than Term {cutoff_term} {cutoff_year}"
        )


    @app.route("/delete_pdfs/<course_code>", methods=["POST"])
    def delete_pdfs(course_code):
        import os

        pdf_dir = os.path.join(app.static_folder, "pdfs")
        deleted = []

        for filename in os.listdir(pdf_dir):
            if filename.startswith(course_code) and filename.lower().endswith(".pdf"):
                full_path = os.path.join(pdf_dir, filename)
                os.remove(full_path)
                deleted.append(filename)

        return render_template("pdf_delete_result.html", deleted=deleted, course_code=course_code)


    @app.route("/pricing_setup")
    def pricing_setup():
        pricing_rows = GroupPricing.query.order_by(GroupPricing.group_priv).all()
        return render_template("pricing_setup.html", pricing=pricing_rows)

    @app.route("/update_pricing_field", methods=["POST"])
    def update_pricing_field():
        data = request.get_json()
        pid = data.get("id")
        field = data.get("field")
        value = data.get("value")

        try:
            row = GroupPricing.query.get(pid)
            if not row:
                return {"success": False, "error": "Pricing row not found"}

            if hasattr(row, field):
                setattr(row, field, float(value))
            else:
                return {"success": False, "error": "Invalid field"}

            db.session.commit()
            return {"success": True}

        except Exception as e:
            return {"success": False, "error": str(e)}
   


# ================================================================
# =======================  ADMIN ROUTES  =====================
# ================================================================


    @app.route('/admin/cleanup_incoming_submissions')
    def cleanup_incoming_submissions():
        """
        Deletes processed incoming submissions older than 40 days.
        Safe to run — unprocessed submissions are never touched.
        """
        cutoff = datetime.utcnow() - timedelta(days=40)

        old = (
            db.session.query(IncomingSubmission)
            .filter(
                IncomingSubmission.processed == True,
                IncomingSubmission.received_at < cutoff
            )
        )

        count = old.count()
        old.delete()
        db.session.commit()

        flash(f"Deleted {count} processed submissions older than 40 days.", "success")
        return redirect(url_for('debug_page'))



    @app.route("/fetch_invite_submissions")
    def fetch_invite_submissions():
        import requests
        import json
        from datetime import datetime

        INVITE_FORM_ID = "253599154628066"
        API_KEY = os.getenv("JOTFORM_API_KEY", "")

        url = f"https://api.jotform.com/form/{INVITE_FORM_ID}/submissions?apiKey={API_KEY}"
        r = requests.get(url)
        data = r.json()

        submissions = data.get("content", [])
        count = 0

        latest = (
            db.session.query(IncomingSubmission)
            .filter(IncomingSubmission.form_id == INVITE_FORM_ID)
            .order_by(IncomingSubmission.received_at.desc())
            .first()
        )
        latest_ts = latest.received_at if latest else None

        for s in submissions:
            submission_id = str(s.get("id"))
            form_id = s.get("form_id")

            # PRIMARY DEDUPE: submission_id
            existing = (
                db.session.query(IncomingSubmission)
                .filter_by(submission_id=submission_id)
                .first()
            )
            if existing:
                continue

            # Compute hash (secondary dedupe only)
            payload_str = json.dumps(s, sort_keys=True)
            payload_hash = hashlib.sha256(payload_str.encode()).hexdigest()

            created_ts = s.get("created_at") or s.get("updated_at")
            try:
                submission_dt = datetime.utcfromtimestamp(int(created_ts))
            except Exception:
                submission_dt = datetime.utcnow()

            if latest_ts and submission_dt <= latest_ts:
                continue

            new_sub = IncomingSubmission(
                submission_id=submission_id,
                form_id=form_id,
                raw_payload=json.dumps(s),
                received_at=submission_dt,
                processed=False,
                needs_client_match=False,
                unique_hash=payload_hash
            )

            db.session.add(new_sub)
            db.session.commit()

            invite = match_submission_to_invite(new_sub)
            if invite:
                invite.submission_id = new_sub.id
                invite.status = "form_received"
                db.session.commit()

            count += 1

        return render_template("fetch_invite_submissions.html", count=count)


    @app.route("/process_all_invites")
    def process_all_invites():
        # Only submissions that are not processed
        pending = (
            db.session.query(IncomingSubmission)
            .filter_by(processed=False)
            .all()
        )

        count = 0

        for sub in pending:
            # Try to match to an invite
            invite = match_submission_to_invite(sub)
            if not invite:
                continue

            # Only process invites that are awaiting_form
            if invite.status != "process":
                continue

            # Mark invite as form_received
            invite.status = "form_received"
            db.session.commit()

            # Process the submission (creates lesson, attaches riders, etc.)
            process_submission(sub)
            count += 1

        return f"Processed {count} invite submissions."

    @app.route("/clear_processed_invites")
    def clear_processed_invites():
        processed = (
            db.session.query(IncomingSubmission)
            .filter_by(processed=True)
            .all()
        )

        count = len(processed)

        for sub in processed:
            db.session.delete(sub)

        db.session.commit()

        return f"Cleared {count} processed invite submissions."


    @app.route("/send_negative_balance_sms", methods=["POST"])
    def send_negative_balance_sms():
        client_name = request.form.get("client_name")
        guardian = request.form.get("guardian") or ""
        mobile = request.form.get("mobile")
        balance = request.form.get("balance")
        tc_balance = request.form.get("tc_balance") or ""
        test_mode = request.form.get("test_mode") == "true"

        # ⭐ NEW — get the EXACT preview text the user saw
        message = request.form.get("final_message")

        # Test mode: redirect to admin number
        if test_mode:
            to_number = current_app.config.get("SMS_ADMIN_NUMBER", "<YOUR_ADMIN_MOBILE>")
        else:
            to_number = mobile

        sender_id = "+61417704671"

        payload = {
            "messages": [
                {
                    "source": "python",
                    "from": sender_id,
                    "body": message,
                    "to": to_number
                }
            ]
        }

        username = current_app.config.get("CLICKSEND_USERNAME", "")
        api_key = current_app.config.get("CLICKSEND_API_KEY", "")

        try:
            response = requests.post(
                "https://rest.clicksend.com/v3/sms/send",
                json=payload,
                auth=(username, api_key),
                timeout=10
            )
            ok = response.status_code == 200
        except Exception as e:
            ok = False
            response_text = str(e)
        else:
            response_text = response.text

        # Log to file
        log_line = (
            f"{datetime.now(ZoneInfo('Australia/Brisbane')).isoformat()} | "
            f"{'TEST MODE' if test_mode else 'LIVE'} | "
            f"{client_name} | {mobile} | balance={balance} | tc_balance={tc_balance} | "
            f"status={'OK' if ok else 'ERROR'} | {response_text}\n"
        )
        os.makedirs("logs", exist_ok=True)
        with open("logs/sms_log.txt", "a", encoding="utf-8") as f:
            f.write(log_line)

        # Save SMS to database if sent OK
        if ok:
            client = Client.query.filter_by(full_name=client_name).first()
            if client:
                entry = SmsLog(
                    client_id=client.client_id,
                    guardian=guardian,
                    mobile=mobile,
                    message_body=message,
                    sent_at=datetime.now(ZoneInfo("Australia/Brisbane"))
                )
                db.session.add(entry)
                db.session.commit()

            return jsonify({"status": "ok"})
        else:
            return jsonify({"status": "error", "detail": response_text}), 500

    @app.route("/minus_balances")
    def minus_balances_page():
        # Ensure balances are fresh
        recalc_all_lessons()

        clients = db.session.query(Client).order_by(Client.full_name).all()
        final_output = []

        for c in clients:
            latest = (
                db.session.query(Lesson)
                .filter(Lesson.client == c.full_name)
                .filter(Lesson.lesson_date <= date.today())
                .order_by(Lesson.lesson_date.desc())
                .first()
            )

            if not latest or latest.balance is None or latest.balance >= 0:
                continue

            history = (
                db.session.query(Lesson)
                .filter(Lesson.client == c.full_name)
                .filter(Lesson.lesson_date <= date.today())
                .order_by(Lesson.lesson_date.desc())
                .all()
            )

            trimmed = []
            for h in history:
                trimmed.append(h)
                if h.balance == 0:
                    break

            # ⭐ NEW: Load last SMS sent to this client
            last_sms = (
                db.session.query(SmsLog)
                .filter_by(client_id=c.client_id)
                .order_by(SmsLog.sent_at.desc())
                .first()
            )

            final_output.append({
                "client": c.full_name,
                "guardian": c.guardian_name or "",
                "mobile": c.mobile,
                "current_balance": latest.balance,
                "lessons": trimmed,

                # ⭐ NEW FIELDS
                "last_sms": last_sms.message_body if last_sms else None,
                "last_sms_time": last_sms.sent_at if last_sms else None
            })
        
        return render_template("minus_balances.html", rows=final_output, date=date)

    @app.route('/horse-management')
    @login_required
    def horse_management_menu():
        return render_template('horse_management_menu.html')

    @app.route('/view_farrier_sms_logs')
    def view_farrier_sms_logs():

        farriers = Farrier.query.order_by(
            Farrier.name
        ).all()

        selected_farrier = request.args.get(
            'farrier_id',
            type=int
        )

        query = FarrierSmsLog.query

        if selected_farrier:

            query = query.filter_by(
                farrier_id=selected_farrier
            )

        logs = (
            query
            .order_by(
                FarrierSmsLog.sent_at.desc()
            )
            .limit(500)
            .all()
        )

        return render_template(
            'view_farrier_sms_logs.html',
            logs=logs,
            farriers=farriers,
            selected_farrier=selected_farrier
        )

    @app.route(
        "/farrier_sms_preview",
        methods=["POST"]
    )
    def farrier_sms_preview():

        farrier_id = int(
            request.form.get("farrier_id")
        )

        horse_ids = request.form.getlist(
            "horse_ids"
        )

        farrier = Farrier.query.get(
            farrier_id
        )

        horses = (
            Horse.query
            .filter(
                Horse.horse_id.in_(horse_ids)
            )
            .order_by(Horse.horse)
            .all()
        )

        message = (
            f"Hi {farrier.name}. "
            "Horses due next visit:\n"
        )

        message += ", ".join(
            h.horse
            for h in horses
        )

        message += "."

        return render_template(
            "farrier_sms_preview.html",
            farrier=farrier,
            horses=horses,
            message=message
        )

    @app.route(
        "/farrier_sms_send",
        methods=["POST"]
    )
    def farrier_sms_send():

        farrier_id = int(
            request.form.get("farrier_id")
        )

        horse_ids = request.form.getlist(
            "horse_ids"
        )

        farrier = Farrier.query.get(
            farrier_id
        )

        horses = (
            Horse.query
            .filter(
                Horse.horse_id.in_(horse_ids)
            )
            .order_by(Horse.horse)
            .all()
        )

        message = (
            f"Hi {farrier.name}. "
            "Horses due next visit:\n"
        )

        message += ", ".join(
            h.horse
            for h in horses
        )

        message += "."

        # ====================================
        # SMS DESTINATION
        # TESTING = MY MOBILE
        # LIVE = FARRIER MOBILE
        # ====================================

        success = send_sms_clicksend(
            # to_number="61430151331",
            to_number=farrier.mobile,
            message=message,
            sender_number=app.config['EQUESTRIAN_SENDER']
        )

        if success:

            log = FarrierSmsLog(
                farrier_id=farrier_id,
                mobile="61430151331",
                horse_list=", ".join(
                    h.horse for h in horses
                ),
                message_body=message,
                sent_at=datetime.now()
            )

            db.session.add(log)
            db.session.commit()

        return redirect(
            url_for(
                "farrier_dashboard",
                farrier_id=farrier_id
            )
        )

    @app.route("/farrier_dashboard")
    def farrier_dashboard():

        farriers = Farrier.query.order_by(
            Farrier.name
        ).all()

        farrier_id = request.args.get(
            "farrier_id",
            type=int
        )

        if farrier_id:

            horses = (
                Horse.query
                .filter_by(
                    farrier_id=farrier_id
                )
                .order_by(Horse.horse)
                .all()
            )

        else:

            horses = (
                Horse.query
                .order_by(Horse.horse)
                .all()
            )

        for horse in horses:

            if horse.last_farrier_visit:

                horse.days_since = (
                    date.today()
                    - horse.last_farrier_visit
                ).days

            else:

                horse.days_since = None

            horse.history = (
                FarrierService.query
                .filter_by(
                    horse_id=horse.horse_id
                )
                .order_by(
                    FarrierService.service_date.desc()
                )
                .limit(6)
                .all()
            )

        return render_template(
            "farrier_dashboard.html",
            farriers=farriers,
            horses=horses,
            selected_farrier_id=farrier_id
        )

    @app.route("/farrier_visit")
    def farrier_visit():

        farriers = Farrier.query.order_by(
            Farrier.name
        ).all()

        farrier_id = request.args.get(
            "farrier_id",
            type=int
        )

        horses = []

        if farrier_id:
            horses = (
                Horse.query
                .filter_by(
                    farrier_id=farrier_id
                )
                .order_by(Horse.horse)
                .all()
            )

        return render_template(
            "farrier_visit.html",
            farriers=farriers,
            horses=horses,
            selected_farrier_id=farrier_id,
            visit_date=date.today()
        )

    @app.route(
        "/save_farrier_visit",
        methods=["POST"]
    )
    def save_farrier_visit():

        from datetime import datetime

        farrier_id = int(
            request.form.get("farrier_id")
        )

        visit_date = datetime.strptime(
            request.form.get("visit_date"),
            "%Y-%m-%d"
        ).date()

        horse_ids = request.form.getlist(
            "horse_ids"
        )

        for horse_id in horse_ids:

            horse_id = int(horse_id)

            db.session.add(
                FarrierService(
                    horse_id=horse_id,
                    farrier_id=farrier_id,
                    service_date=visit_date
                )
            )

            horse = Horse.query.get(horse_id)

            if horse:
                horse.last_farrier_visit = visit_date

        db.session.commit()

        return redirect(
            url_for(
                "farrier_visit",
                farrier_id=farrier_id,
                saved=1
            )
        )

    @app.route("/manage_teachers")
    def manage_teachers_page():
        rows = db.session.query(Teacher).order_by(Teacher.teacher).all()
        return render_template("manage_teachers.html", teachers=rows)

    @app.route("/teachers", methods=["POST"])
    def add_teacher():
        name = request.form.get("teacher", "").strip()
        if name:
            db.session.add(Teacher(teacher=name))
            db.session.commit()
        return redirect(url_for("manage_teachers_page"))

    @app.route("/teachers/delete/<int:tid>", methods=["POST"])
    def delete_teacher(tid):
        row = db.session.query(Teacher).get(tid)
        if row:
            db.session.delete(row)
            db.session.commit()
        return redirect(url_for("manage_teachers_page"))


    @app.route(
        "/shoeing_types/update/<int:sid>",
        methods=["POST"]
    )
    def update_shoeing_type(sid):

        row = ShoeingType.query.get_or_404(sid)

        row.description = request.form.get(
            "description"
        )

        row.active = "active" in request.form

        db.session.commit()

        return redirect(
            url_for("manage_shoeing_types")
        )

    @app.route("/manage_shoeing_types")
    def manage_shoeing_types():
        shoeing_types = ShoeingType.query.order_by(
            ShoeingType.description
        ).all()

        return render_template(
            "manage_shoeing_types.html",
            shoeing_types=shoeing_types
        )

    @app.route("/shoeing_types/add", methods=["POST"])
    def add_shoeing_type():
        description = request.form.get(
            "description",
            ""
        ).strip()

        if description:
            db.session.add(
                ShoeingType(
                    description=description
                )
            )

            db.session.commit()

        return redirect(
            url_for("manage_shoeing_types")
        )


    @app.route("/manage_horses")
    def manage_horses_page():
        rows = db.session.query(Horse).order_by(Horse.orderpdk).all()

        farriers = Farrier.query.order_by(
            Farrier.name
        ).all()

        shoeing_types = ShoeingType.query.order_by(
            ShoeingType.description
        ).all()

        return render_template(
            "manage_horses.html",
            horses=rows,
            farriers=farriers,
            shoeing_types=shoeing_types
        )


    @app.route("/horses", methods=["POST"])
    def add_horse():
        horse = request.form.get("horse", "").strip()
        orderpdk = request.form.get("orderpdk", "").strip()
        age = request.form.get("age")
        sex = request.form.get("sex", "").strip()

        db.session.add(
            Horse(
                horse=horse,
                orderpdk=orderpdk,
                age=age,
                sex=sex
            )
        )

        db.session.commit()

        return redirect(url_for("manage_horses_page"))

    @app.route('/course_reference')
    def course_reference():
        courses = CourseReference.query.order_by(CourseReference.sort_order).all()
        times = Time.query.order_by(Time.timerange).all()

        pricing_rows = GroupPricing.query.all()
        pricing = {p.group_priv: p for p in pricing_rows}

        return render_template(
            'course_reference.html',
            courses=courses,
            times=times,
            pricing=pricing
        )


    @app.route('/update_course_reference_field', methods=['POST'])
    def update_course_reference_field():
        data = request.get_json()
        cid = data.get('id')
        field = data.get('field')
        value = data.get('value')

        print("UPDATE:", field, value)

        course = CourseReference.query.get(cid)
        if not course:
            return jsonify(success=False, error="Course not found")

        allowed = {
            "course_code",
            "display_label",
            "day_of_week",
            "timerange",
            "lesson_type",
            "group_priv",
            "active"
        }

        if field not in allowed:
            return jsonify(success=False, error="Invalid field")

        if field == "course_code":
            existing = CourseReference.query.filter_by(course_code=value).first()
            if existing and existing.id != course.id:
                return jsonify(success=False, error="Course code already exists")

        try:
            if field == "active":
                setattr(course, field, bool(int(value)))
            else:
                setattr(course, field, value)

            db.session.flush()

            course.sort_order = compute_sort_order(
                course.day_of_week,
                course.timerange
            )

            db.session.commit()
            renumber_all_courses()
            return jsonify(success=True)

        except Exception as e:
            db.session.rollback()
            return jsonify(success=False, error=str(e))



    @app.route('/add_course_reference')
    def add_course_reference():
        new_course = CourseReference(
            course_code="NEW",
            display_label="New Course",
            day_of_week="Monday",
            timerange="07:00 - 08:00",
            lesson_type="Arena",
            group_priv="CC",
            active=True
        )

        new_course.sort_order = compute_sort_order(
            new_course.day_of_week,
            new_course.timerange
        )

        db.session.add(new_course)
        db.session.commit()
        renumber_all_courses()
        return redirect(url_for('course_reference'))


    @app.route('/delete_course_reference', methods=['POST'])
    def delete_course_reference():
        course_id = request.json.get('id')
        course = CourseReference.query.get(course_id)
        if course:
            db.session.delete(course)
            db.session.commit()
            renumber_all_courses()
            return jsonify(success=True)
        return jsonify(success=False, error="Course not found")

    @app.route('/fix_sort_orders', methods=['POST'])
    def fix_sort_orders():
        courses = CourseReference.query.all()
        for c in courses:
            c.sort_order = compute_sort_order(c.day_of_week, c.timerange)
        db.session.commit()
        renumber_all_courses()
        return ("", 204)


    @app.route("/horses/delete/<int:hid>", methods=["POST"])
    def delete_horse(hid):
        row = db.session.query(Horse).get(hid)
        if row:
            db.session.delete(row)
            db.session.commit()
        return redirect(url_for("manage_horses_page"))

    @app.route("/horses/update/<int:hid>", methods=["POST"])
    def update_horse_inline(hid):
        row = db.session.query(Horse).get(hid)

        if row:
            row.horse = request.form.get("horse")

            orderpdk = request.form.get("orderpdk")
            row.orderpdk = int(orderpdk) if orderpdk else None

            age = request.form.get("age")
            row.age = int(age) if age else None

            sex = request.form.get("sex")
            row.sex = sex if sex else None

            row.farrier_id = (
                request.form.get("farrier_id") or None
            )

            row.shoeing_type_id = (
                request.form.get("shoeing_type_id") or None
            )

            interval = request.form.get(
                "farrier_interval_days"
            )

            row.farrier_interval_days = (
                int(interval) if interval else 42
            )

            db.session.commit()

        return redirect(url_for("manage_horses_page"))

    @app.route("/horses/edit/<int:hid>")
    def edit_horse_page(hid):
        row = db.session.query(Horse).get(hid)
        return render_template("edit_horse.html", horse=row)

    @app.route("/horses/edit/<int:hid>", methods=["POST"])
    def edit_horse_save(hid):
        row = db.session.query(Horse).get(hid)
        if row:
            row.horse = request.form.get("horse")
            row.orderpdk = request.form.get("orderpdk")
            row.age = request.form.get("age")
            row.sex = request.form.get("sex")
            db.session.commit()
        return redirect(url_for("manage_horses_page"))


    @app.route("/manage_blockout_dates_page")
    def manage_blockout_dates_page():
        blockouts = BlockoutDate.query.order_by(BlockoutDate.block_date).all()
        times = Time.query.order_by(Time.timerange).all()
        return render_template(
            "blockout_dates.html",
            blockouts=blockouts,
            times=times
        )

    @app.route("/manage_blockout_ranges")
    def manage_blockout_ranges_page():
        return render_template("blockout_ranges.html")

    @app.route('/blockout_dates', methods=['GET','POST'])
    def manage_blockout_dates():
        if request.method == 'POST':
            raw_date = request.form.get('block_date')
            reason = request.form.get('reason','').strip()
            block_date = datetime.strptime(raw_date, '%Y-%m-%d').date()
            db.session.add(BlockoutDate(block_date=block_date, reason=reason))
            db.session.commit()
            flash(f"Blockout added: {block_date} ({reason})", "success")
        rows = db.session.query(BlockoutDate).order_by(BlockoutDate.block_date).all()
        return render_template('blockout_dates.html', blockouts=rows)

    @app.route('/blockout_dates/delete/<int:row_id>', methods=['POST'])
    def delete_blockout_date(row_id):
        row = db.session.query(BlockoutDate).get(row_id)
        if row:
            db.session.delete(row)
            db.session.commit()
            flash("Blockout removed.", "success")
        return redirect(url_for('manage_blockout_dates'))

    @app.route('/blockout_ranges', methods=['GET','POST'])
    def manage_blockout_ranges():
        if request.method == 'POST':
            start_raw = request.form.get('start_date')
            end_raw = request.form.get('end_date')
            reason = request.form.get('reason','').strip()
            start_date = datetime.strptime(start_raw, '%Y-%m-%d').date()
            end_date = datetime.strptime(end_raw, '%Y-%m-%d').date()
            db.session.add(BlockoutRange(start_date=start_date, end_date=end_date, reason=reason))
            db.session.commit()
            flash(f"Blockout range added: {start_date} → {end_date} ({reason})", "success")
        rows = db.session.query(BlockoutRange).order_by(BlockoutRange.start_date).all()
        return render_template('blockout_ranges.html', blockouts=rows)

    @app.route('/blockout_ranges/delete/<int:row_id>', methods=['POST'])
    def delete_blockout_range(row_id):
        row = db.session.query(BlockoutRange).get(row_id)
        if row:
            db.session.delete(row)
            db.session.commit()
            flash("Blockout range removed.", "success")
        return redirect(url_for('manage_blockout_ranges'))

    @app.route("/api/check_blockouts", methods=["POST"])
    def api_check_blockouts():
        from datetime import datetime, timedelta, date

        data = request.get_json() or {}

        start_date_str = data.get("start_date")
        freq = (data.get("freq") or "S").strip()  # "S" (single), "W" (weekly), "F" (fortnightly)

        if not start_date_str:
            return {"blocked": False, "blocked_dates": []}

        start_date = datetime.strptime(start_date_str, "%Y-%m-%d").date()
        end_of_year = date(start_date.year, 12, 24)

        # Build candidate dates using same pattern as your lesson recurrence
        if freq == "S":
            dates = [start_date]
        elif freq == "F":
            dates = []
            d = start_date
            while d <= end_of_year:
                dates.append(d)
                d += timedelta(days=14)
        elif freq == "W":
            dates = []
            d = start_date
            while d <= end_of_year:
                dates.append(d)
                d += timedelta(days=7)
        else:
            dates = [start_date]

        # Load blockouts from your tables
        block_dates = {
            b.block_date: (b.reason or "")
            for b in db.session.query(BlockoutDate).all()
        }
        block_ranges = list(db.session.query(BlockoutRange).all())

        def is_blocked(d):
            if d in block_dates:
                return True, (block_dates[d] or "Single‑day blockout")
            for r in block_ranges:
                if r.start_date <= d <= r.end_date:
                    reason = r.reason or f"Range {r.start_date} → {r.end_date}"
                    return True, reason
            return False, ""

        blocked_list = []
        for d in dates:
            blocked, reason = is_blocked(d)
            if blocked:
                blocked_list.append({
                    "date": d.strftime("%Y-%m-%d"),
                    "reason": reason,
                })

        return {
            "blocked": bool(blocked_list),
            "blocked_dates": blocked_list,
        }


    @app.route("/new_lesson", methods=["POST"])
    def new_lesson():
        import re
        from datetime import datetime, timedelta, date
        print("DEBUG FORM:", dict(request.form))

        lesson_date_str = request.form.get("date")
        lesson_id       = request.form.get("lesson_id")
        start_raw       = request.form.get("start", "")
        end_raw         = request.form.get("end", "")
        price_pl        = request.form.get("price_pl", "$0.00")
        lesson_type     = request.form.get("lesson_type", "Arena")
        group_priv      = request.form.get("group_priv", "")
        freq            = request.form.get("recurrence_type", "").strip()
        if freq not in ["S", "W", "F"]:
            freq = "S"

        respect_blockouts = request.form.get("respect_blockouts", "yes")

        time_frame_raw = request.form.get("time_frame")

        if time_frame_raw:
            try:
                start_raw, end_raw = [s.strip() for s in time_frame_raw.split("-")]
            except Exception:
                return "Invalid time_frame format", 400

        client_mode   = request.form.get("client_mode", "existing")
        client_id_raw = request.form.get("client_id")
        client_name   = request.form.get("client_name", "").strip()
        client_phone  = request.form.get("client_phone", "").strip()
        horse         = request.form.get("horse", "").strip()

        weight_kg = request.form.get("weight_kg")
        height_cm = request.form.get("height_cm")
        notes     = request.form.get("notes")

        print("DEBUG FORM:", dict(request.form))

        def _parse_times(start_label, end_form):
            if end_form and str(end_form).strip():
                start_token = (str(start_label).split('-')[0]).strip() if start_label else ''
                return start_token, str(end_form).strip()

            m = re.match(r'^\s*(\d{1,2}:\d{2})\s*-\s*(\d{1,2}:\d{2})', str(start_label or ''))
            if m:
                return m.group(1), m.group(2)

            return (str(start_label or '').strip(), str(end_form or '').strip())

        def _clean_time_range(time_range):
            parts = [p.strip() for p in str(time_range or "").split('-') if p.strip()]
            if len(parts) >= 2:
                return f"{parts[0]} - {parts[-1]}"
            return str(time_range or "").strip()

        # ---------------------------------------------------------
        # EDIT EXISTING LESSON
        # ---------------------------------------------------------
        if lesson_id:
            db.session.rollback()

            lesson = Lesson.query.get(int(lesson_id))
            if not lesson:
                return redirect(url_for("lessons_by_date", date=lesson_date_str))

            end_effective   = end_raw.strip()
            start_effective = start_raw.strip()

            if not end_effective:
                existing_tf = lesson.time_frame or ""
                m = re.match(r'^\s*(\d{1,2}:\d{2})\s*-\s*(\d{1,2}:\d{2})', existing_tf)
                if m:
                    if not start_effective:
                        start_effective = m.group(1)
                    end_effective = m.group(2)

            start_token, end_token = _parse_times(start_effective or lesson.time_frame, end_effective)
            time_range = _clean_time_range(f"{start_token} - {end_token}")
            time_frame = time_range

            existing_range = db.session.query(Time).filter_by(timerange=time_range).first()
            if not existing_range:
                db.session.add(Time(timerange=time_range))
                db.session.commit()

            if client_mode == "new":
                # Only requirement: a name
                if client_name.strip():
                    new_client = Client(
                        full_name = client_name.strip(),
                        mobile    = (client_phone or "").strip() or None,
                        weight_kg = weight_kg or None,
                        height_cm = height_cm or None,
                        notes     = notes or "",
                        age       = request.form.get("age") or None
                    )
                    db.session.add(new_client)
                    db.session.flush()
                    client_id = new_client.client_id
                else:
                    # No name = cannot create client
                    client_id = None

            lesson.lesson_date = datetime.strptime(lesson_date_str, "%Y-%m-%d").date() if lesson_date_str else lesson.lesson_date
            lesson.time_frame  = time_frame
            lesson.price_pl    = parse_money(price_pl)
            lesson.lesson_type = lesson_type
            lesson.group_priv  = group_priv
            if freq:
                lesson.freq = freq
            lesson.horse       = horse

            db.session.commit()

            # ⭐ LOG: EDIT
            log_admin_action(
                f"Lesson updated for {lesson.client} on {lesson.lesson_date} "
                f"({lesson.time_frame}, {lesson.lesson_type} {lesson.group_priv})"
            )

            try:
                if freq in ["W", "F"] and group_priv not in ["J", "CT", "CC", "D"]:
                    future_lessons = Lesson.query.filter(
                        Lesson.client == lesson.client,
                        Lesson.lesson_date > lesson.lesson_date
                    ).order_by(Lesson.lesson_date).all()

                    for fl in future_lessons:
                        fl.horse = horse

                    db.session.commit()
            except Exception as e:
                print("[DEBUG] Cascade error:", e)

            return redirect(url_for("lessons_by_date", date=lesson_date_str))

        # ---------------------------------------------------------
        # CREATE NEW LESSON(S)
        # ---------------------------------------------------------
        start_token, end_token = _parse_times(start_raw, end_raw)
        time_range = _clean_time_range(f"{start_token} - {end_token}")

        if lesson_type not in ["Payment", "Voucher CR", "Camp"]:
            if not start_token or not end_token or "-" not in time_range:
                print("[DEBUG] Missing or invalid time range for NEW lesson, rejecting.")
                return redirect(url_for("lessons_by_date", date=lesson_date_str))
        else:
            start_token = ""
            end_token = ""
            time_range = ""
            time_frame = ""

        time_frame = time_range

        existing_range = db.session.query(Time).filter_by(timerange=time_range).first()
        if not existing_range:
            db.session.add(Time(timerange=time_range))
            db.session.commit()

        if client_mode == "new":
            # Only requirement: a name
            if client_name.strip():
                new_client = Client(
                    full_name = client_name.strip(),
                    mobile    = (client_phone or "").strip() or None,
                    weight_kg = weight_kg or None,
                    height_cm = height_cm or None,
                    notes     = notes or "",
                    age       = request.form.get("age") or None
                )
                db.session.add(new_client)
                db.session.flush()
                client_id = new_client.client_id
            else:
                client_id = None
        else:
            client_id = int(client_id_raw) if client_id_raw and str(client_id_raw).isdigit() else None

        if client_id:
            client_obj = Client.query.get(client_id)
            canonical_name = client_obj.full_name if client_obj else client_name
        else:
            canonical_name = client_name

        block_dates  = {b.block_date for b in db.session.query(BlockoutDate).all()}
        block_ranges = [(r.start_date, r.end_date) for r in db.session.query(BlockoutRange).all()]

        def is_blocked(d):
            if d in block_dates:
                return True
            for start_d, end_d in block_ranges:
                if start_d <= d <= end_d:
                    return True
            return False

        start_date = datetime.strptime(lesson_date_str, "%Y-%m-%d").date()
        end_of_year = date(start_date.year, 12, 24)

        if freq == "S":
            dates = [start_date]
        elif freq == "F":
            dates = []
            d = start_date
            while d <= end_of_year:
                dates.append(d)
                d += timedelta(days=14)
        elif freq == "W":
            dates = []
            d = start_date
            while d <= end_of_year:
                dates.append(d)
                d += timedelta(days=7)
        else:
            dates = [start_date]

        added = 0
        for d in dates:
            blocked = is_blocked(d)
            print(f"[DEBUG] candidate={d} blocked={blocked} respect_blockouts={respect_blockouts}")

            if respect_blockouts == "yes" and blocked:
                # ⭐ LOG: SKIPPED BLOCKOUT
                log_admin_action(
                    f"Lesson skipped for {canonical_name} on {d} due to blockout"
                )
                continue

            payment_raw = request.form.get("payment", "").replace("$", "").strip()
            try:
                payment_val = float(payment_raw) if payment_raw else 0
            except:
                payment_val = 0

            lesson = Lesson(
                lesson_date=d,
                time_frame=time_frame,
                price_pl=parse_money(price_pl),
                payment=payment_val,
                lesson_type=lesson_type,
                group_priv=group_priv,
                freq=freq,
                client=canonical_name,
                horse=horse,
            )
            db.session.add(lesson)
            added += 1

            # ⭐ LOG: NEW LESSON
            log_admin_action(
                f"Lesson created for {canonical_name} on {d} "
                f"({time_frame}, {lesson_type} {group_priv})"
            )

        db.session.commit()
        print(f"[DEBUG] commit done, total lessons added={added}")

        if request.headers.get("X-Requested-With") == "fetch":
            return "OK", 200

        return redirect(url_for("lessons_by_date", date=lesson_date_str))


    @app.route("/save_all_lessons", methods=["POST"])
    def save_all_lessons():
        data = request.get_json()
        print("RAW JSON RECEIVED:", data)

        date = data.get("date")
        lessons = data.get("lessons", [])
        teacher_blocks = data.get("teacher_blocks", [])

        if not date:
            return {"status": "error", "message": "Missing date"}, 400

        try:
            # Always start clean

            # --------------------------------------------------------
            # SAVE LESSONS
            # --------------------------------------------------------
            for item in lessons:
                lesson_id = item.get("lesson_id")
                if not lesson_id:
                    continue  # safety: never create lessons

                lesson = Lesson.query.get(lesson_id)
                if not lesson:
                    continue

                # ---------------------------
                # SANITIZE MONEY FIELDS
                # ---------------------------
                import re
                payment_raw = re.sub(r"[^\d.\-]", "", item.get("payment") or "")
                price_raw   = re.sub(r"[^\d.\-]", "", item.get("price_pl") or "")

                # PAYMENT (FIX ZERO BUG)
                if payment_raw is not None and payment_raw.strip() != "":
                    try:
                        old_payment = float(lesson.payment or 0.0)

                        new_payment = float(payment_raw)

                        lesson.payment = new_payment

                        if (
                            new_payment > 0 and
                            old_payment != new_payment
                        ):
                            log_payment_received(
                                lesson.client,
                                new_payment
                            )
                    except ValueError:
                        pass
                else:
                    lesson.payment = 0.0

                # PRICE PER LESSON (FIX ZERO BUG)
                if price_raw is not None and price_raw.strip() != "":
                    try:
                        lesson.price_pl = float(price_raw)
                    except ValueError:
                        pass
                else:
                    lesson.price_pl = 0.0

                # ---------------------------
                # NORMAL FIELDS
                # ---------------------------
                horse_val = item.get("horse")
                print("DEBUG HORSE RECEIVED:", repr(horse_val), "for lesson", lesson_id)

                if horse_val in ("", None, "None"):
                    horse_val = ""

                lesson.horse = horse_val
                lesson.attendance = (item.get("attendance") or "")

                gp_val = item.get("group_priv")
                if gp_val not in ("", None, "None"):
                    lesson.group_priv = gp_val

                lt_val = item.get("lesson_type")
                if lt_val not in ("", None, "None"):
                    lesson.lesson_type = lt_val

                teacher_val = item.get("teacher")
                if teacher_val not in ("", None, "None"):
                    lesson.teacher = teacher_val

                # ---------------------------
                # CLIENT NOTES
                # ---------------------------
                notes_val = item.get("notes")
                if notes_val not in ("", None, "None"):
                    if lesson.client:
                        client_obj = Client.query.filter_by(full_name=lesson.client).first()
                        if client_obj:
                            client_obj.notes = notes_val

                # ---------------------------
                # TIME REQUIREMENTS (Payment / Voucher CR EXEMPT)
                # ---------------------------
                lt_val = item.get("lesson_type")

                # ---------------------------
                # TIME REQUIREMENTS (Payment / Voucher CR / Camp EXEMPT)
                # ---------------------------
                lt_val = item.get("lesson_type")

                if lt_val in ["Payment", "Voucher CR", "Camp"]:
                    lesson.start = ""
                    lesson.end = ""
                else:
                    lesson.start = item.get("start")
                    lesson.end   = item.get("end")

                # ---------------------------
                # CARRY-FORWARD ENGINE
                # ---------------------------
                if lesson.freq in ("W", "F") and lesson.horse not in ("", None, "None"):

                    future_lessons = (
                        Lesson.query
                        .filter(
                            Lesson.client == lesson.client,
                            Lesson.lesson_date > lesson.lesson_date
                        )
                        .order_by(Lesson.lesson_date)
                        .all()
                    )

                    step = 7 if lesson.freq == "W" else 14

                    for fl in future_lessons:
                        delta = (fl.lesson_date - lesson.lesson_date).days

                        if delta % step == 0:
                            old_att = fl.attendance
                            fl.horse = lesson.horse
                            fl.attendance = old_att

            # --------------------------------------------------------
            # SAVE TEACHER BLOCKS
            # --------------------------------------------------------
            incoming_ids = set()

            for tb in teacher_blocks:
                tb_id = tb.get("id")
                block_key = tb.get("block_key") or ""
                horse = tb.get("horse") or ""
                teacher_name = tb.get("teacher_name") or ""
                notes = tb.get("notes") or ""

                if tb_id:
                    incoming_ids.add(int(tb_id))
                    obj = TeacherBlock.query.get(int(tb_id))
                    if obj:
                        obj.block_key = block_key
                        obj.horse = horse
                        obj.teacher_name = teacher_name
                        obj.notes = notes
                else:
                    new_tb = TeacherBlock(
                        block_key=block_key,
                        horse=horse,
                        teacher_name=teacher_name,
                        notes=notes,
                        date=date
                    )
                    db.session.add(new_tb)
                    db.session.flush()
                    incoming_ids.add(new_tb.id)

            existing = TeacherBlock.query.filter_by(date=date).all()
            for obj in existing:
                if obj.id not in incoming_ids:
                    db.session.delete(obj)

            # --------------------------------------------------------
            # FINAL COMMIT
            # --------------------------------------------------------

            db.session.commit()
            print("✅ COMMIT OK")
            return {"status": "ok"}, 200

        except Exception as e:
            db.session.rollback()
            print("🔥 ERROR:", e)
            return {"status": "error", "message": str(e)}, 500





    @app.route('/delete_client_lessons/<int:client_id>', methods=['POST'])
    def delete_client_lessons(client_id):
        mode = (request.form.get('mode') or '').strip()
        group_priv = (request.form.get('group_priv') or '').strip()
        cutoff_str = (request.form.get('cutoff_date') or '').strip()

        # Default to today if no date provided
        cutoff_date = date.today()
        if cutoff_str:
            try:
                cutoff_date = datetime.strptime(cutoff_str, "%Y-%m-%d").date()
            except ValueError:
                flash("Invalid cutoff date format, using today instead.", "warning")

        client = db.session.query(Client).get(client_id)
        if not client:
            flash("Client not found.", "danger")
            return redirect(url_for('debug_page'))

        if mode == "all":
            db.session.query(Lesson).filter(
                func.lower(func.trim(Lesson.client)) == func.lower(func.trim(client.full_name)),
                Lesson.lesson_date >= cutoff_date
            ).delete(synchronize_session=False)

        elif mode == "group_priv" and group_priv:
            db.session.query(Lesson).filter(
                func.lower(func.trim(Lesson.client)) == func.lower(func.trim(client.full_name)),
                Lesson.lesson_date >= cutoff_date,
                func.lower(func.trim(Lesson.group_priv)) == group_priv.lower()
            ).delete(synchronize_session=False)

        else:
            flash("Invalid delete request.", "danger")
            return redirect(url_for('client_view', client=client.full_name))

        db.session.commit()
        flash(f"Delete executed for {client.full_name} from {cutoff_date}", "success")
        log_admin_action(f"Delete executed for {client.full_name} from {cutoff_date}", user="system")
        return redirect(url_for('client_view', client=client.full_name))





    @app.route('/admin/logs')
    def view_admin_logs():
        log_dir = LOG_ROOT
        logs = []
        try:
            # Collect all admin log files
            for fname in sorted(os.listdir(log_dir), reverse=True):
                if fname.startswith("admin_actions_") and fname.endswith(".log"):
                    path = os.path.join(log_dir, fname)
                    with open(path, "r", encoding="utf-8") as f:
                        logs.append((fname, f.read()))
        except Exception as e:
            logs.append(("Error", f"Failed to read logs: {e}"))
        return render_template("admin_logs.html", logs=logs)

    @app.route('/admin/disclaimer_logs')
    @login_required
    def view_disclaimer_logs():
        log_dir = "/var/log/cherbonapp"
        logs = []

        try:
            for fname in sorted(os.listdir(log_dir), reverse=True):
                if fname.startswith("disclaimers_") and fname.endswith(".log"):
                    path = os.path.join(log_dir, fname)
                    with open(path, "r", encoding="utf-8") as f:
                        logs.append((fname, f.read()))
        except Exception as e:
            logs.append(("Error", f"Failed to read disclaimer logs: {e}"))

        return render_template("admin_logs.html", logs=logs)


    @app.route('/admin/payment_logs')
    @login_required
    def view_payment_logs():
        logs = []

        try:
            for fname in sorted(os.listdir(LOG_ROOT), reverse=True):

                if fname.startswith("payments_") and fname.endswith(".log"):

                    path = os.path.join(LOG_ROOT, fname)

                    with open(path, "r", encoding="utf-8") as f:
                        logs.append((fname, f.read()))

        except Exception as e:
            logs.append(
                ("Error", f"Failed to read payment logs: {e}")
            )

        return render_template(
            "admin_logs.html",
            logs=logs
        )



    @app.route('/admin/reindex', methods=['POST'])
    def reindex_tables():
        try:
            tables = ['lessons', 'clients', 'teacher_time']
            for table in tables:
                db.session.execute(text(f'REINDEX TABLE {table};'))
            db.session.commit()
            flash('Reindexing completed successfully.', 'success')
            log_admin_action(f"Reindexed tables: {', '.join(tables)}", user="system")
        except Exception as e:
            db.session.rollback()
            flash(f'Reindexing failed: {str(e)}', 'danger')
            log_admin_action(f"Reindex failed: {str(e)}", user="system")
        return redirect(url_for('debug_page'))





    @app.route('/trailride_enquiries', methods=['GET'])
    def trailride_enquiries():
        page = request.args.get('page', 1, type=int)

        pagination = (TrailRideSubmission.query
                      .filter_by(processed=False, ignored=False)
                      .order_by(TrailRideSubmission.received_at.desc())
                      .paginate(page=page, per_page=20, error_out=False))

        display_rows = []

        # Filters
        filter_name = request.args.get('name', '').strip().lower()
        filter_phone = request.args.get('phone', '').strip()
        filter_email = request.args.get('email', '').strip().lower()
        filter_match = request.args.get('match', '')

        needs_commit = False

        for e in pagination.items:
            payload = e.raw_payload
            riders = extract_riders_from_submission(payload)
            contact = get_main_contact_fields(payload)

            # NORMALISE PHONE + EMAIL
            phone = contact.get("phone")
            email = contact.get("email")

            if isinstance(phone, dict):
                phone = phone.get("full") or phone.get("value") or phone.get("text") or ""
            if isinstance(email, dict):
                email = email.get("value") or email.get("text") or email.get("full") or ""

            if phone:
                phone = str(phone).replace("-", "").replace(" ", "").strip()

            phone = phone or ""
            email = email or ""

            contact["phone"] = phone
            contact["email"] = email

            # SAFE MAIN NAME EXTRACTION
            if riders and isinstance(riders, list) and len(riders) > 0 and riders[0].get("name"):
                main_name = riders[0]["name"]
            else:
                main_name = "(no riders)"

            rider_count = len(riders)

            # MATCHING LOGIC
            matches = match_existing_client(
                name=main_name,
                phone=phone,
                email=email
            )

            has_match = len(matches) > 0
            multiple_matches = len(matches) > 1

            if e.needs_client_match != multiple_matches:
                e.needs_client_match = multiple_matches
                needs_commit = True

            # ⭐ NEW — Extract extra JotForm fields
            answers = payload.get("answers", {})

            preferred_day = answers.get("90", {}).get("answer") or ""
            preferred_time = answers.get("91", {}).get("answer") or ""
            comments = answers.get("15", {}).get("answer") or ""

            # FILTERS
            if filter_name and filter_name not in main_name.lower():
                continue
            if filter_phone and filter_phone not in phone:
                continue
            if filter_email and filter_email not in email.lower():
                continue
            if filter_match == "yes" and not has_match:
                continue
            if filter_match == "no" and has_match:
                continue
            if filter_match == "multi" and not multiple_matches:
                continue

            display_rows.append({
                "id": e.id,
                "main_name": main_name,
                "phone": phone,
                "email": email,
                "rider_count": rider_count,
                "created_at": e.received_at.strftime("%d %b %Y %I:%M %p"),
                "riders": riders,
                "has_match": has_match,
                "multiple_matches": multiple_matches,
                "match_count": len(matches),

                # ⭐ NEW FIELDS
                "preferred_day": preferred_day,
                "preferred_time": preferred_time,
                "comments": comments
            })

        if needs_commit:
            db.session.commit()

        # Ensure newest first after filtering
        display_rows.sort(
            key=lambda x: datetime.strptime(x["created_at"], "%d %b %Y %I:%M %p"),
            reverse=True
        )

        return render_template(
            'trailride_enquiries.html',
            enquiries=display_rows,
            pagination=pagination,
            times=Time.query.order_by(Time.timerange).all()
        )


    @app.route('/archive_old_trailride_submissions')
    def archive_old_trailride_submissions():
        cutoff = datetime.utcnow() - timedelta(days=28)

        old_rows = TrailRideSubmission.query.filter(
            TrailRideSubmission.received_at < cutoff
        ).all()

        for row in old_rows:
            row.ignored = True   # ⭐ prevents JotForm re-fetching

        db.session.commit()

        flash(f"Archived {len(old_rows)} submissions older than 28 days.", "success")
        return redirect(url_for('trailride_enquiries'))

    @app.route('/count_old_trailride_submissions')
    def count_old_trailride_submissions():
        cutoff = datetime.utcnow() - timedelta(days=28)
        count = TrailRideSubmission.query.filter(
            TrailRideSubmission.received_at < cutoff
        ).count()
        return {"count": count}

    @app.route('/trailride_enquiries/process', methods=['POST'])
    def trailride_enquiries_process():
        enquiry_id = request.form.get("process_enquiry")

        if not enquiry_id:
            flash("No enquiry selected.", "warning")
            return redirect(url_for('trailride_enquiries'))

        # Safe int converter
        def to_int(val):
            try:
                return int(val)
            except:
                return None

        enquiry = TrailRideSubmission.query.get(enquiry_id)
        if not enquiry or enquiry.processed:
            flash("Enquiry not found or already processed.", "warning")
            return redirect(url_for('trailride_enquiries'))

        # ---------------------------------------------------------
        # IGNORE BRANCH — permanently hide this enquiry
        # ---------------------------------------------------------
        if request.form.get(f"ignore_{enquiry_id}") == "1":
            enquiry.ignored = True
            enquiry.processed = True
            enquiry.processed_at = datetime.utcnow()
            db.session.commit()
            flash("Enquiry ignored.", "info")
            return redirect(url_for('trailride_enquiries'))

        payload = enquiry.raw_payload
        riders = extract_riders_from_submission(payload)
        contact = get_main_contact_fields(payload)

        # ---------------------------------------------------------
        # NORMALISE PHONE + EMAIL
        # ---------------------------------------------------------
        phone = contact.get("phone")
        email = contact.get("email")

        if isinstance(phone, dict):
            phone = phone.get("full") or phone.get("value") or phone.get("text") or ""
        if isinstance(email, dict):
            email = email.get("value") or email.get("text") or email.get("full") or ""

        if phone:
            phone = str(phone).replace("-", "").replace(" ", "").strip()

        phone = phone or ""
        email = email or ""

        contact["phone"] = phone
        contact["email"] = email

        # ---------------------------------------------------------
        # SELECTED RIDERS FROM CHECKBOXES
        # ---------------------------------------------------------
        selected_riders = []
        for i in range(1, 15):
            if request.form.get(f"process_rider_{enquiry_id}_{i}"):
                selected_riders.append(i)

        if not selected_riders:
            flash("No riders selected.", "warning")
            return redirect(url_for('trailride_enquiries'))

        # ---------------------------------------------------------
        # BOOKING FIELDS FROM FORM (per enquiry)
        # ---------------------------------------------------------
        booking_date = request.form.get(f"booking_date_{enquiry_id}") or ""
        booking_time = request.form.get(f"booking_time_{enquiry_id}") or ""
        lesson_type = request.form.get(f"lesson_type_{enquiry_id}") or "Trail Ride"
        price_per_rider = request.form.get(f"price_per_rider_{enquiry_id}") or "0"
        payment_per_rider = request.form.get(f"payment_per_rider_{enquiry_id}") or "0"
        group_priv = request.form.get(f"group_priv_{enquiry_id}") or "P"

        # ---------------------------------------------------------
        # VALIDATE DATE + TIME (STAFF-PROOF)
        # ---------------------------------------------------------
        if not booking_date or not booking_time:
            flash("Please select BOTH a date and a time before processing.", "danger")
            return redirect(url_for('trailride_enquiries'))

        # ---------------------------------------------------------
        # CREATE LESSON ROWS + ENSURE CLIENT EXISTS
        # ---------------------------------------------------------
        for idx in selected_riders:
            r = riders[idx - 1] if idx - 1 < len(riders) else None
            if not r:
                continue

            rider_name = r.get("name") or ""
            rider_name = smart_proper_name(r.get("name") or "")
            rider_mobile = phone
            rider_email = email
            rider_age = r.get("age")
            rider_height = r.get("height_cm")
            rider_weight = r.get("weight_kg")


            # -----------------------------------------------------
            # ENSURE CLIENT EXISTS
            # -----------------------------------------------------
            existing_client = Client.query.filter(
                func.lower(Client.full_name) == rider_name.lower()
            ).first()

            if not existing_client:
                client = Client(
                    full_name=rider_name,
                    mobile=rider_mobile,
                    email_primary=rider_email,
                    age=rider_age,
                    height_cm=rider_height,
                    weight_kg=rider_weight
                )
                db.session.add(client)
                db.session.flush()
                is_new_client = True
            else:
                client = existing_client
                is_new_client = False

            # -----------------------------------------------------
            # CREATE LESSON (BALANCE = 0.0)
            # -----------------------------------------------------
            lesson = Lesson(
                lesson_date=booking_date,
                time_frame=booking_time,
                client=client.full_name,
                horse="",
                payment=float(payment_per_rider),
                price_pl=float(price_per_rider),
                attendance="",
                balance=0.0,
                lesson_type=lesson_type,
                group_priv=group_priv,
                block_key="",
            )

            db.session.add(lesson)

            # -----------------------------------------------------
            # CASCADE RECALC FOR EXISTING CLIENTS
            # -----------------------------------------------------
            if not is_new_client:
                recalc_client_cascade(client.full_name)

        # ---------------------------------------------------------
        # MARK ENQUIRY AS PROCESSED
        # ---------------------------------------------------------
        enquiry.processed = True
        enquiry.processed_at = datetime.utcnow()

        # ---------------------------------------------------------
        # COMMIT + REDIRECT
        # ---------------------------------------------------------
        db.session.commit()
        flash("Selected riders processed and lessons created.", "success")
        return redirect(url_for('trailride_enquiries'))



    @app.route('/fetch_trailride_submissions')
    def fetch_trailride_submissions():
        api_key = os.getenv("JOTFORM_API_KEY")
        if not api_key:
            flash("Missing JOTFORM_API_KEY", "danger")
            return redirect(url_for('trailride_enquiries'))

        cutoff_date = datetime.utcnow() - timedelta(days=30)

        latest = (TrailRideSubmission.query
                  .order_by(TrailRideSubmission.received_at.desc())
                  .first())

        latest_ts = latest.received_at if latest else cutoff_date

        url = (
            f"https://api.jotform.com/form/{TRAIL_FORM_ID}/submissions"
            f"?apiKey={api_key}"
            f"&limit=1000"
            f"&filter[created_at][gt]={latest_ts.strftime('%Y-%m-%d %H:%M:%S')}"
        )

        response = requests.get(url)
        data = response.json()

        submissions = data.get("content", [])

        imported = 0
        skipped = 0

        for sub in submissions:
            submission_id = sub.get("id")
            if not submission_id:
                continue

            existing = TrailRideSubmission.query.filter_by(submission_id=submission_id).first()
            if existing:
                skipped += 1
                continue

            created_at_str = sub.get("created_at")
            if created_at_str:
                created_at = datetime.strptime(created_at_str, "%Y-%m-%d %H:%M:%S")
                if created_at < cutoff_date:
                    skipped += 1
                    continue

            incoming = TrailRideSubmission(
                submission_id=submission_id,
                form_id=TRAIL_FORM_ID,
                raw_payload=sub,
                received_at=created_at,
                processed=False,
                jotform_id=submission_id
            )

            db.session.add(incoming)
            imported += 1

        db.session.commit()

        flash(f"Imported {imported} new submissions, skipped {skipped}.", "success")
        return redirect(url_for('trailride_enquiries'))


    @app.route('/trailride_enquiries/ignore/<int:id>')
    def trailride_enquiries_ignore(id):
        enquiry = TrailRideSubmission.query.get(id)
        if not enquiry:
            flash("Enquiry not found.", "danger")
            return redirect(url_for('trailride_enquiries'))

        enquiry.ignored = True
        db.session.commit()

        flash("Enquiry ignored.", "info")
        return redirect(url_for('trailride_enquiries'))


    @app.route("/fetch_general_enquiries")
    def fetch_general_enquiries():
        import requests
        from datetime import datetime
        from models import GeneralEnquirySubmission
        from helpers_jf import GENERAL_ENQUIRY_FORM_ID, parse_general_enquiry_payload

        api_key = current_app.config.get("JOTFORM_API_KEY")
        if not api_key:
            flash("Missing JotForm API key", "danger")
            return redirect(url_for("general_enquiries"))

        url = f"https://api.jotform.com/form/{GENERAL_ENQUIRY_FORM_ID}/submissions?apiKey={api_key}"
        response = requests.get(url)
        data = response.json()

        if data.get("responseCode") != 200:
            flash("Failed to fetch from JotForm", "danger")
            return redirect(url_for("general_enquiries"))

        submissions = data.get("content", [])
        new_count = 0

        for sub in submissions:
            submission_id = sub.get("id")
            created_at = sub.get("created_at")

            existing = GeneralEnquirySubmission.query.filter_by(submission_id=submission_id).first()
            if existing:
                continue

            parsed = parse_general_enquiry_payload(sub)

            entry = GeneralEnquirySubmission(
                submission_id=submission_id,
                created_at=datetime.strptime(created_at, "%Y-%m-%d %H:%M:%S"),
                rider_name=parsed["rider_name"],
                rider_age=parsed["rider_age"],
                rider_height_cm=parsed["rider_height_cm"],
                rider_weight_kg=parsed["rider_weight_kg"],
                email_address=parsed["email_address"],
                mobile_phone=parsed["mobile_phone"],
                comments=parsed["comments"],
                ignored=False
            )

            db.session.add(entry)
            new_count += 1

        db.session.commit()

        flash(f"Imported {new_count} new enquiries.", "success")
        return redirect(url_for("general_enquiries"))


    @app.route("/general_enquiries")
    def general_enquiries():
        from models import GeneralEnquirySubmission, Time
        from datetime import date

        enquiries = (
            GeneralEnquirySubmission.query
            .filter_by(ignored=False, processed=False)
            .order_by(GeneralEnquirySubmission.created_at.desc())
            .all()
        )

        times = Time.query.order_by(Time.timerange).all()
        current_date = date.today().strftime("%Y-%m-%d")

        return render_template(
            "general_enquiries.html",
            enquiries=enquiries,
            times=times,
            current_date=current_date
        )


    @app.route("/ignore_general_enquiry/<int:enquiry_id>")
    def ignore_general_enquiry(enquiry_id):
        from models import GeneralEnquirySubmission

        entry = GeneralEnquirySubmission.query.get(enquiry_id)
        if not entry:
            return "Not found", 404

        entry.ignored = True
        db.session.commit()

        return redirect(url_for("general_enquiries"))


    @app.route("/general_enquiry/<int:enquiry_id>")
    def view_general_enquiry(enquiry_id):
        from models import GeneralEnquirySubmission

        entry = GeneralEnquirySubmission.query.get(enquiry_id)
        if not entry:
            return "Not found", 404

        return render_template("general_enquiry_view.html", e=entry)

    @app.route("/general_enquiries_process", methods=["POST"])
    def general_enquiries_process():
        enquiry_id = request.form.get("process_enquiry")

        if not enquiry_id:
            flash("No enquiry selected.", "warning")
            return redirect(url_for('general_enquiries'))

        from models import GeneralEnquirySubmission, Client, Lesson
        from datetime import datetime
        from sqlalchemy import func

        enquiry = GeneralEnquirySubmission.query.get(enquiry_id)
        if not enquiry or enquiry.ignored:
            flash("Enquiry not found or already processed.", "warning")
            return redirect(url_for('general_enquiries'))

        # -------------------------------
        # NAME NORMALISATION
        # -------------------------------
        def clean_name(name):
            if not name:
                return ""
            name = " ".join(name.split())      # collapse multiple spaces
            return name.title()                # proper case

        # IGNORE BRANCH
        if request.form.get(f"ignore_{enquiry_id}") == "1":
            enquiry.ignored = True
            enquiry.processed = True
            enquiry.processed_at = datetime.utcnow()
            db.session.commit()
            flash("Enquiry ignored.", "info")
            return redirect(url_for('general_enquiries'))

        # BOOKING FIELDS
        booking_date = request.form.get(f"booking_date_{enquiry_id}")
        booking_time = request.form.get(f"booking_time_{enquiry_id}")
        lesson_type = request.form.get(f"lesson_type_{enquiry_id}")
        group_priv = request.form.get(f"group_priv_{enquiry_id}")
        price_per_rider = float(request.form.get(f"price_per_rider_{enquiry_id}") or 0)
        payment_per_rider = float(request.form.get(f"payment_per_rider_{enquiry_id}") or 0)

        if not booking_date or not booking_time:
            flash("Please select BOTH a date and a time.", "danger")
            return redirect(url_for('general_enquiries'))

        # SINGLE RIDER CHECKBOX
        if not request.form.get(f"process_rider_{enquiry_id}_1"):
            flash("No rider selected.", "warning")
            return redirect(url_for('general_enquiries'))

        # CLEANED RIDER DETAILS
        rider_name = smart_proper_name(enquiry.rider_name)
        rider_mobile = enquiry.mobile_phone.strip() if enquiry.mobile_phone else ""
        rider_email = enquiry.email_address.strip() if enquiry.email_address else ""

        # ENSURE CLIENT EXISTS
        existing_client = Client.query.filter(
            func.lower(Client.full_name) == rider_name.lower()
        ).first()

        if not existing_client:
            client = Client(
                full_name=rider_name,
                mobile=rider_mobile,
                email_primary=rider_email
            )
            db.session.add(client)
            db.session.flush()
        else:
            client = existing_client

        # CREATE LESSON
        lesson = Lesson(
            lesson_date=booking_date,
            time_frame=booking_time,
            client=client.full_name,
            horse="",
            payment=payment_per_rider,
            price_pl=price_per_rider,
            attendance="",
            balance=0.0,
            lesson_type=lesson_type,
            group_priv=group_priv,
            block_key=""
        )

        db.session.add(lesson)

        # MARK ENQUIRY AS PROCESSED
        enquiry.processed = True
        enquiry.processed_at = datetime.utcnow()

        db.session.commit()

        flash("General enquiry processed and lesson created.", "success")
        return redirect(url_for('general_enquiries'))

    @app.route('/archive_old_general_enquiries')
    def archive_old_general_enquiries():
        cutoff = datetime.utcnow() - timedelta(days=28)

        old_rows = GeneralEnquirySubmission.query.filter(
            GeneralEnquirySubmission.created_at < cutoff
        ).all()

        for row in old_rows:
            row.ignored = True   # ⭐ prevents JotForm re-fetching

        db.session.commit()

        flash(f"Archived {len(old_rows)} General Enquiries older than 28 days.", "success")
        return redirect(url_for('general_enquiries'))

    @app.route('/count_old_general_enquiries')
    def count_old_general_enquiries():
        cutoff = datetime.utcnow() - timedelta(days=28)
        count = GeneralEnquirySubmission.query.filter(
            GeneralEnquirySubmission.created_at < cutoff
        ).count()
        return {"count": count}


    @app.route('/send_invoice')
    def send_invoice():
        import win32com.client
        from datetime import datetime

        lesson_id = request.args.get('lesson_id')
        if not lesson_id:
            return "Missing lesson ID", 400

        lesson = db.session.query(Lesson).get(int(lesson_id))
        if not lesson:
            return "Lesson not found", 404

        client = db.session.query(Client).filter(
                func.lower(func.trim(Client.full_name)) == func.lower(func.trim(lesson.client))
        ).first()
        if not client:
            return "Client not found", 404

        # Format email
        outlook = win32com.client.Dispatch("Outlook.Application")
        mail = outlook.CreateItem(0)
        mail.To = client.email_primary or client.guardian_contact or "your@email.com"
        mail.Subject = f"Invoice for {lesson.lesson_date.strftime('%d %b %Y')}"
        mail.Body = f"""Hi {client.guardian_name},

Please find your invoice for the lesson on {lesson.lesson_date.strftime('%A, %d %B %Y')}.

Client: {client.full_name}
Horse: {lesson.horse}
Time: {lesson.time_frame}
Amount: ${lesson.price_pl:.2f}

Let us know if you have any questions.

Thanks,
Cherbon Waters Admin
"""
        mail.Display()  # Use mail.Send() to send immediately

        return "Invoice email opened in Outlook"




    @app.route('/update_invoice_flag', methods=['POST'])
    def update_invoice_flag():
        cid = int(request.form.get('client_id'))
        flag = 'invoice_required' in request.form
        client = db.session.query(Client).get(cid)
        if client:
            client.invoice_required = flag
            db.session.commit()
        return redirect(url_for('client_view', client=client.full_name))

    """
    @app.post("/recalculate_client")
    def recalculate_client():
        client = request.form.get("client")

        # get all lessons for this client
        lessons = Lesson.query.filter_by(client=client).all()

        for l in lessons:
            carry = l.carry_fwd or 0
            payment = l.payment or 0
            price = l.price_pl or 0
            att = (l.attendance or '').strip().upper()

            balance = carry + payment
            if att in ['Y', 'N']:
                balance -= price

            l.balance = balance

        db.session.commit()

        flash(f"Lessons recalculated for client: {client}", "success")
        return redirect(url_for('client_view', client_filter=client), code=303)
    """

    @app.route('/notifications/clear_processed')
    def clear_processed():
        db.session.query(IncomingSubmission).filter(
            (IncomingSubmission.processed == True) |
            (IncomingSubmission.processed.is_(None))
        ).delete(synchronize_session=False)
        db.session.commit()
        return redirect(url_for('notifications'))

    @app.route("/save_teacher_slots", methods=["POST"])
    def save_teacher_slots():
        data = request.get_json()
        date = data.get("date")
        slots = data.get("slots", {})

        for slot_num, teacher_name in slots.items():
            slot = TeacherSlot.query.filter_by(
                lesson_date=date,
                slot_number=int(slot_num)
            ).first()

            if not slot:
                slot = TeacherSlot(
                    lesson_date=date,
                    slot_number=int(slot_num)
                )
                db.session.add(slot)

            slot.teacher_name = teacher_name or ""

        db.session.commit()
        return jsonify({"status": "ok"})

    # ---------------------------------------------------------
    # INACTIVE ROUTE: SAVE T1–T5 TEACHER SLOT FLAGS
    # Reason: System now fast; unified main Save button handles
    #         all T1–T5 tag persistence. This route is parked
    #         for future use if needed.
    # ---------------------------------------------------------
    # @app.route("/save_t_slots", methods=["POST"])
    # def save_t_slots():
    #     data = request.get_json() or {}
    #
    #     # Expected payload structure:
    #     # {
    #     #     "date": "2026-03-24",
    #     #     "lessons": [
    #     #         { "lesson_id": 123, "T1": True,  "T2": False,
    #     #           "T3": False, "T4": False, "T5": False },
    #     #         { "lesson_id": 124, "T1": False, "T2": True,
    #     #           "T3": False, "T4": False, "T5": False }
    #     #     ]
    #     # }
    #
    #     print("Received T-slot payload:", data)
    #
    #     return jsonify({"status": "ok"}), 200

    @app.route("/save_teacher_blocks", methods=["POST"])
    def save_teacher_blocks():
        try:
            data = request.get_json()
            date = data.get("date")
            incoming = data.get("teacher_blocks", [])

            # Load existing rows for this date
            existing = TeacherBlock.query.filter_by(date=date).all()
            existing_by_id = {tb.id: tb for tb in existing}

            incoming_ids = []

            # Process incoming rows
            for item in incoming:
                tb_id = item.get("id")

                if tb_id and tb_id in existing_by_id:
                    # Update existing
                    tb = existing_by_id[tb_id]
                    tb.block_key = item["block_key"]
                    tb.horse = item["horse"]
                    tb.teacher_name = item["teacher_name"]
                    tb.notes = item["notes"]
                    incoming_ids.append(tb_id)

                else:
                    # Insert new
                    tb = TeacherBlock(
                        date=date,
                        block_key=item["block_key"],
                        horse=item["horse"],
                        teacher_name=item["teacher_name"],
                        notes=item["notes"]
                    )
                    db.session.add(tb)
                    db.session.flush()  # get ID
                    incoming_ids.append(tb.id)

            # Delete rows removed in UI
            for tb in existing:
                if tb.id not in incoming_ids:
                    db.session.delete(tb)

            db.session.commit()
            return jsonify({"status": "ok"})

        except Exception as e:
            print("DB ERROR:", e)
            db.session.rollback()
            return jsonify({"error": str(e)}), 500

    @app.route('/manage_teacher_times', methods=['GET'])
    def manage_teacher_times():
        rows = db.session.query(TeacherTime).order_by(
            TeacherTime.teacher_key,
            TeacherTime.weekday,
            TeacherTime.time
        ).all()

        grouped = {}
        for r in rows:
            grouped.setdefault(r.teacher_key, {}).setdefault(r.weekday, []).append(r)

        teacher_keys = [f"Teacher {i}" for i in range(1, 6)]
        for teacher in teacher_keys:
            grouped.setdefault(teacher, {})
            for weekday in range(7):
                grouped[teacher].setdefault(weekday, [])

        return render_template('manage_teacher_times_grouped.html',
                               grouped=grouped,
                               teacher_keys=teacher_keys)

    @app.route('/manage_teacher_times/add', methods=['POST'])
    def add_teacher_time():
        teacher_key = (request.form.get('teacher_key') or '').strip()
        weekday = request.form.get('weekday')
        time_input = (request.form.get('time') or '').strip()

        if not teacher_key or not weekday or not time_input:
            flash("Missing teacher, weekday, or time.", "danger")
            return redirect(url_for('manage_teacher_times'))

        # Normalize separators (e.g., "11.00" -> "11:00", "11 00" -> "11:00")
        raw_time = time_input
        time_norm = re.sub(r'[.\s]+', ':', raw_time)

        # Validate basic HH:MM shape
        m = re.match(r'^(\d{1,2}):(\d{1,2})$', time_norm)
        if not m:
            flash(f"Invalid time format: '{raw_time}'. Use HH:MM (e.g., 09:30).", "danger")
            return redirect(url_for('manage_teacher_times'))

        hour = int(m.group(1))
        minute = int(m.group(2))

        # Bounds check
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            flash(f"Out-of-range time: '{raw_time}'. Use 00:00 to 23:59.", "danger")
            return redirect(url_for('manage_teacher_times'))

        # Zero-pad to canonical HH:MM
        time_val = f"{hour:02d}:{minute:02d}"

        try:
            weekday_int = int(weekday)
        except Exception:
            weekday_int = 0

        t = TeacherTime(teacher_key=teacher_key, weekday=weekday_int, time=time_val)
        db.session.add(t)
        db.session.commit()
        flash(f"Added {teacher_key} - weekday {weekday_int} at {time_val}.", "success")
        return redirect(url_for('manage_teacher_times'))

    @app.route('/manage_teacher_times/delete/<int:row_id>', methods=['POST'])
    def delete_teacher_time(row_id):
        row = db.session.query(TeacherTime).get(row_id)
        if row:
            db.session.delete(row)
            db.session.commit()
        return redirect(url_for('manage_teacher_times'))







    @app.route("/debug_dates")
    def debug_dates():
        out = []
        for l in Lesson.query.order_by(Lesson.lesson_id.asc()).all():
            out.append(f"{l.lesson_id} | {repr(l.client)} | {repr(l.lesson_date)} | {type(l.lesson_date)}")
        return "<br>".join(out)




    @app.route('/admin/seed_jotform_ids')
    def seed_jotform_ids():
        rows = db.session.query(IncomingSubmission).all()
        updated = 0

        for row in rows:
            submission_id = str(row.form_id)
            riders = parse_jotform_payload(row.raw_payload)

            for rider in riders:
                # Use your existing fuzzy matching logic
                matches = rider.get("matches", [])
                existing = matches[0] if matches else None

                if existing:
                    # Seed the JotForm submission ID
                    existing.jotform_submission_id = submission_id
                    updated += 1

        db.session.commit()
        return f"Seed complete. Updated {updated} clients."

    def extract_start(t):
        if not t:
            return ""
        # Lessons always use "HH:MM - HH:MM"
        return t.split("-")[0].strip()


    def get_start_from_block_key(block_key):
        parts = block_key.split("_")
        if len(parts) < 2:
            return ""

        # The second segment ALWAYS contains the real start time
        raw = parts[1]

        # Extract digits from the time segment
        digits = "".join(ch for ch in raw if ch.isdigit())
        if len(digits) < 4:
            return ""

        hhmm = digits[:4]
        formatted = hhmm[:2] + ":" + hhmm[2:]

        # Look up the real timerange in the times table
        all_times = Time.query.all()
        for t in all_times:
            t_digits = "".join(ch for ch in t.timerange if ch.isdigit())
            if t_digits.startswith(hhmm):
                return t.timerange.split("-")[0].strip()

        # fallback
        return formatted

    def rebuild_full_timerange(start_time):
        # start_time = "HH:MM"
        digits = "".join(ch for ch in start_time if ch.isdigit())
        if len(digits) < 4:
            return start_time

        hhmm = digits[:4]

        # Look up in Time table
        all_times = Time.query.all()
        for t in all_times:
            t_digits = "".join(ch for ch in t.timerange if ch.isdigit())
            if t_digits.startswith(hhmm):
                return t.timerange  # full "HH:MM - HH:MM"




    @app.route('/save_txt', methods=['POST'])
    def save_txt():
        try:
            selected_date = request.args.get("selected_date")
            if not selected_date:
                return {"error": "Missing selected_date"}, 400

            day = datetime.strptime(selected_date, "%Y-%m-%d").date()
            today_str = day.strftime("%d-%m-%y")
            selected_date_str = selected_date
            filename = f"lesson_schedule_{today_str}.txt"

            # --- Pull all horses ---
            horses = [
                (h.horse or "").strip()
                for h in db.session.query(Horse).order_by(Horse.orderpdk).all()
                if (h.horse or "").strip()
            ]

            # --- Pull lessons ---
            lessons = db.session.query(Lesson).filter(
                Lesson.lesson_date == day
            ).order_by(Lesson.time_frame.asc()).all()

            # --- Merge UI state into lessons ---
            ui_state = request.get_json(silent=True) or {}
            ui_lessons = {str(item["lesson_id"]): item for item in ui_state.get("lessons", [])}

            for l in lessons:
                lid = str(l.lesson_id)
                if lid in ui_lessons:
                    ui = ui_lessons[lid]

                    if ui.get("horse"):
                        l.horse = ui["horse"]

                    if ui.get("time"):
                        l.time_frame = rebuild_full_timerange(ui["time"])

                    if ui.get("attendance"):
                        l.attendance = ui["attendance"]

                    if ui.get("teacher"):
                        l.teacher = ui["teacher"]

            # --- Pull teacher blocks ---
            teacher_blocks = TeacherBlock.query.filter_by(date=selected_date_str).all()


            teacher_block_times = []
            for tb in teacher_blocks:
                start = get_start_from_block_key(tb.block_key)
                if start and tb.horse:
                    teacher_block_times.append((tb.horse.strip(), start + "*"))

            # --- Build time slots (include teacher block times) ---
            lesson_times = {
                extract_start(l.time_frame)
                for l in lessons
                if l.time_frame
            }

            block_times = {
                t.replace("*", "")
                for (_, t) in teacher_block_times
            }

            time_slots = sorted(lesson_times | block_times)

            # --- Build empty schedule matrix ---
            schedule = {h: {slot: "" for slot in time_slots} for h in horses}

            # --- Fill schedule with lessons ---
            for l in lessons:
                h = (l.horse or "").strip()
                if not h or h not in schedule:
                    continue

                if (l.attendance or "").upper() == "C":
                    continue

                slot = extract_start(l.time_frame)
                if slot not in time_slots:
                    continue

                if (l.lesson_type or "").strip() == "Trail Ride":
                    disp = f"{slot}T"
                else:
                    disp = slot

                schedule[h][slot] = disp

            # --- Insert teacher block times ---
            for horse, t in teacher_block_times:
                base = t.replace("*", "")
                if horse in schedule and base in schedule[horse]:
                    existing = schedule[horse][base]

                    # If lesson exists (e.g., "10:15" or "10:15T"), append "*"
                    if existing:
                        if "*" not in existing:
                            schedule[horse][base] = existing + "*"
                    else:
                        # Empty cell → insert teacher block time directly
                        schedule[horse][base] = t

            # --- Build TXT output ---
            columns = ["Horse"] + time_slots

            col_widths = []
            for col in columns:
                if col == "Horse":
                    max_len = max(len(h) for h in horses)
                else:
                    max_len = max(len(schedule[h].get(col, "")) for h in horses)
                    max_len = max(max_len, len(col))
                col_widths.append(max(max_len, 5))

            def fmt_row(cells):
                return "| " + " | ".join(
                    str(c).ljust(col_widths[i]) for i, c in enumerate(cells)
                ) + " |"

            header = f"Lesson Schedule for {today_str}"
            header_line = fmt_row(columns)
            underline = "|" + "|".join("_" * (w + 2) for w in col_widths) + "|"

            lines = [header, "", header_line, underline]

            for h in horses:
                row = [h] + [schedule[h][slot] for slot in time_slots]
                lines.append(fmt_row(row))
                lines.append(underline)

            full_text = "\n".join(lines)

            return Response(
                full_text,
                mimetype="text/plain",
                headers={
                    "Content-Disposition": f"attachment; filename={filename}"
                }
            )

        except Exception as e:
            return {"error": str(e)}, 500

    @app.route('/save_xlsx', methods=['POST'])
    def save_xlsx():
        try:
            selected_date = request.args.get("selected_date")
            if not selected_date:
                return {"error": "Missing selected_date"}, 400

            day = datetime.strptime(selected_date, "%Y-%m-%d").date()
            selected_date_str = selected_date  # TeacherBlock stores date as string
            today_str = day.strftime("%d-%m-%y")
            filename = f"lesson_schedule_{today_str}.xlsx"

            # --- Pull all horses ---
            horses = [
                (h.horse or "").strip()
                for h in db.session.query(Horse).order_by(Horse.orderpdk).all()
                if (h.horse or "").strip()
            ]

            # --- Pull lessons ---
            lessons = db.session.query(Lesson).filter(
                Lesson.lesson_date == day
            ).order_by(Lesson.time_frame.asc()).all()

            # --- Merge UI state ---
            ui_state = request.get_json(silent=True) or {}
            ui_lessons = {str(item["lesson_id"]): item for item in ui_state.get("lessons", [])}

            for l in lessons:
                lid = str(l.lesson_id)
                if lid in ui_lessons:
                    ui = ui_lessons[lid]

                    if ui.get("horse"):
                        l.horse = ui["horse"]
                    if ui.get("time"):
                        l.time_frame = rebuild_full_timerange(ui["time"])
                    if ui.get("attendance"):
                        l.attendance = ui["attendance"]
                    if ui.get("teacher"):
                        l.teacher = ui["teacher"]

            # --- Pull teacher blocks ---
            teacher_blocks = TeacherBlock.query.filter_by(date=selected_date_str).all()

            teacher_block_times = []
            for tb in teacher_blocks:
                start = get_start_from_block_key(tb.block_key)
                if start and tb.horse:
                    teacher_block_times.append((tb.horse.strip(), start + "*"))

            # --- Build time slots ---
            lesson_times = {
                extract_start(l.time_frame)
                for l in lessons
                if l.time_frame
            }

            block_times = {
                t.replace("*", "")
                for (_, t) in teacher_block_times
            }

            time_slots = sorted(lesson_times | block_times)

            # --- Build schedule ---
            schedule = {h: {slot: "" for slot in time_slots} for h in horses}

            # --- Fill lessons ---
            for l in lessons:
                h = (l.horse or "").strip()
                if not h or h not in schedule:
                    continue
                if (l.attendance or "").upper() == "C":
                    continue

                slot = extract_start(l.time_frame)
                if slot not in time_slots:
                    continue

                disp = f"{slot}T" if (l.lesson_type or "").strip() == "Trail Ride" else slot
                schedule[h][slot] = disp

            # --- Insert teacher blocks ---
            for horse, t in teacher_block_times:
                base = t.replace("*", "")
                if horse in schedule and base in schedule[horse]:
                    existing = schedule[horse][base]

                    if existing:
                        if "*" not in existing:
                            schedule[horse][base] = existing + "*"
                    else:
                        schedule[horse][base] = t

            # --- Excel output ---
            out_dir = "/home/schedule_exports"
            os.makedirs(out_dir, exist_ok=True)
            excel_path = os.path.join(out_dir, filename)

            from openpyxl import Workbook
            from openpyxl.styles import Font, Alignment, Border, Side

            wb = Workbook()
            ws = wb.active
            ws.title = "Lesson Schedule"

            columns = ["Horse"] + time_slots
            ws.append(columns)

            for h in horses:
                row = [h] + [schedule[h][slot] for slot in time_slots]
                ws.append(row)

            bold_font = Font(bold=True)
            center_align = Alignment(horizontal='center', vertical='center')
            thin_border = Border(
                left=Side(style='thin'),
                right=Side(style='thin'),
                top=Side(style='thin'),
                bottom=Side(style='thin')
            )

            for row in ws.iter_rows():
                for cell in row:
                    cell.font = bold_font
                    cell.alignment = center_align
                    cell.border = thin_border

            ws.page_margins.left   = 0.2
            ws.page_margins.right  = 0.2
            ws.page_margins.top    = 0.1
            ws.page_margins.bottom = 0.1
            ws.page_margins.header = 0.0
            ws.page_margins.footer = 0.0
            ws.page_setup.orientation = ws.ORIENTATION_LANDSCAPE
            ws.page_setup.fitToWidth = 1
            ws.page_setup.fitToHeight = 0
            ws.page_setup.paperSize = ws.PAPERSIZE_A4

            for col in ws.columns:
                max_length = max(len(str(cell.value or "")) for cell in col)
                adjusted_width = max(max_length + 2, 10)
                ws.column_dimensions[col[0].column_letter].width = adjusted_width

            wb.save(excel_path)

            return send_file(excel_path, as_attachment=True)

        except Exception as e:
            return {"error": str(e)}, 500

    @app.route('/save_grid_override', methods=['POST'])
    def save_grid_override():
        data = request.get_json()

        override_date = data.get('date')
        time_label = data.get('time')
        teacher_index = data.get('teacher')
        state = data.get('state')

        if not (override_date and time_label and teacher_index is not None):
            return jsonify(success=False, error="Missing fields"), 400

        try:
            conn = get_db()
            cur = conn.cursor()

            cur.execute("""
                INSERT INTO teacher_grid_overrides (override_date, time_label, teacher_index, state)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (override_date, time_label, teacher_index)
                DO UPDATE SET state = EXCLUDED.state, updated_at = NOW();
            """, (override_date, time_label, teacher_index, state))

            conn.commit()
            cur.close()

            return jsonify(success=True)

        except Exception as e:
            conn.rollback()
            return jsonify(success=False, error=str(e)), 500

    @app.route('/reset_grid_overrides', methods=['POST'])
    def reset_grid_overrides():
        data = request.get_json()
        override_date = data.get('date')

        if not override_date:
            return jsonify({'status': 'error', 'message': 'Missing date'}), 400

        conn = get_db()
        cur = conn.cursor()

        cur.execute("""
            DELETE FROM teacher_grid_overrides
            WHERE override_date = %s
        """, (override_date,))

        conn.commit()
        cur.close()

        return jsonify({'status': 'ok'})


    @app.route("/debug_order/<client>")
    def debug_order(client):
        lessons = Lesson.query.filter_by(client=client).order_by(
            Lesson.lesson_date.asc(),
            Lesson.lesson_id.asc()
        ).all()

        out = []
        for l in lessons:
            out.append(f"{l.lesson_id} | {l.lesson_date} | {l.time_frame}")
        return "<br>".join(out)

    @app.route("/save_weekly_events", methods=["POST"])
    def save_weekly_events():
        fy = request.form.get("fy")

        for key, value in request.form.items():
            if key.startswith("event1_") or key.startswith("event2_") or key.startswith("notes_"):
                field, week_start_str = key.split("_")
                week_start = datetime.strptime(week_start_str, "%Y-%m-%d").date()

                row = (
                    WeeklyEvent.query
                    .filter_by(week_start=week_start, fy=fy)
                    .first()
                )

                if not row:
                    row = WeeklyEvent(
                        week_start=week_start,
                        fy=fy
                    )
                    db.session.add(row)

                setattr(row, field, value.strip())

        db.session.commit()
        return redirect(f"/summaries?fy={fy}")


    @app.route("/recalc_all_lessons", methods=["POST"])
    def recalc_all_lessons_route():
        try:
            recalc_all_lessons()   # call your function
            return "OK", 200
        except Exception as e:
            print("Recalc error:", e)
            return "ERROR", 500



    @app.route('/debug_payload/<int:id>')
    def debug_payload(id):
        row = db.session.query(IncomingSubmission).get(id)
        print(row.raw_payload)
        return "Printed to console"

    @app.route("/client/<int:client_id>/change_price", methods=["POST"])
    def change_client_price(client_id):
        mode = request.form.get("mode")
        group_priv = request.form.get("group_priv")
        cutoff_date = request.form.get("cutoff_date")
        new_price = request.form.get("new_price")

        if not group_priv:
            flash("Group Priv is required.", "danger")
            return redirect(url_for("client_view", client_id=client_id))

        if not new_price:
            flash("New price is required.", "danger")
            return redirect(url_for("client_view", client_id=client_id))

        # Get client full name (lessons.client stores the name, not ID)
        client_obj = Client.query.get(client_id)
        client_name = client_obj.full_name

        db.session.execute(
            text("""
                UPDATE lessons
                SET price_pl = :new_price
                WHERE client = :client_name
                  AND group_priv = :group_priv
                  AND lesson_date >= :cutoff_date
            """),
            {
                "new_price": new_price,
                "client_name": client_name,
                "group_priv": group_priv,
                "cutoff_date": cutoff_date
            }
        )

        db.session.commit()
        return redirect(url_for("client_view", client_id=client_id))


    @app.route("/client/<int:client_id>/change_time", methods=["POST"])
    def change_client_time(client_id):
        mode = request.form.get("mode")
        cutoff = request.form.get("cutoff_date")
        gp = request.form.get("group_priv")
        new_time = request.form.get("new_time")

        if not new_time or not cutoff or not gp:
            return {"status": "error", "message": "Missing data"}, 400

        cutoff_date = datetime.strptime(cutoff, "%Y-%m-%d").date()

        client = Client.query.get(client_id)
        if not client:
            return {"status": "error", "message": "Client not found"}, 404

        lessons = (
            Lesson.query
            .filter(
                Lesson.client == client.full_name,
                Lesson.lesson_date == cutoff_date,   # single date only
                Lesson.group_priv == gp
            )
            .all()
        )

        for l in lessons:
            l.time_frame = new_time

        db.session.commit()
        recalc_all_lessons()

        return redirect(url_for("client_view", client_id=client_id))


    @app.route("/client/<int:client_id>/change_horse", methods=["POST"])
    def change_client_horse(client_id):
        mode = request.form.get("mode")
        group_priv = request.form.get("group_priv")
        cutoff_date = request.form.get("cutoff_date")
        new_horse_id = request.form.get("new_horse")

        if not group_priv:
            flash("Group Priv is required.", "danger")
            return redirect(url_for("client_view", client_id=client_id))

        # Get client full name (lessons.client stores the name)
        client_obj = Client.query.get(client_id)
        client_name = client_obj.full_name

        # Get horse name (lessons.horse stores the name)
        horse_obj = Horse.query.get(new_horse_id) if new_horse_id else None
        horse_name = horse_obj.horse if horse_obj else None

        # ---------------------------------------------------------
        # CHANGE ALL FUTURE LESSONS TO A NEW HORSE
        # ---------------------------------------------------------
        if mode == "change_horse":
            db.session.execute(
                text("""
                    UPDATE lessons
                    SET horse = :horse_name
                    WHERE client = :client_name
                      AND group_priv = :group_priv
                      AND lesson_date >= :cutoff_date
                """),
                {
                    "horse_name": horse_name,
                    "client_name": client_name,
                    "group_priv": group_priv,
                    "cutoff_date": cutoff_date
                }
            )

        # ---------------------------------------------------------
        # ASSIGN HORSE ONLY IF EMPTY
        # ---------------------------------------------------------
        elif mode == "assign_if_empty":
            db.session.execute(
                text("""
                    UPDATE lessons
                    SET horse = :horse_name
                    WHERE client = :client_name
                      AND group_priv = :group_priv
                      AND lesson_date >= :cutoff_date
                      AND (horse IS NULL OR horse = '')
                """),
                {
                    "horse_name": horse_name,
                    "client_name": client_name,
                    "group_priv": group_priv,
                    "cutoff_date": cutoff_date
                }
            )

        # ---------------------------------------------------------
        # NEW MODE: CHANGE HORSE X → Y FROM CUTOFF
        # ---------------------------------------------------------
        elif mode == "change_horse_specific":
            old_horse = request.form.get("old_horse")

            db.session.execute(
                text("""
                    UPDATE lessons
                    SET horse = :new_horse
                    WHERE client = :client_name
                      AND group_priv = :group_priv
                      AND lesson_date >= :cutoff_date
                      AND horse = :old_horse
                """),
                {
                    "new_horse": horse_name,
                    "client_name": client_name,
                    "group_priv": group_priv,
                    "cutoff_date": cutoff_date,
                    "old_horse": old_horse
                }
            )

        db.session.commit()
        return redirect(url_for("client_view", client_id=client_id))


    @app.route("/phone_lookup", methods=["GET", "POST"])
    def phone_lookup():
        client = None
        number = ""

        if request.method == "POST":
            number = (request.form.get("phone") or "").strip()
            clean = "".join(filter(str.isdigit, number))

            client = Client.query.filter(
                Client.mobile == clean
            ).first()

        return render_template("phone_lookup.html", client=client, number=number)


    @app.route("/client/<int:client_id>/change_lesson_type_group", methods=["POST"])
    def change_lesson_type_group(client_id):

        VALID_TYPES = [
            "Arena", "Roundyard", "Trail Ride", "Go Gallop",
            "Party", "Comp", "Camp"
        ]

        VALID_GROUP_PRIV = [
            "CC", "CT", "G", "GT", "IC", "J",
            "P", "P2", "P3", "P4",
            "SP1", "SP2", "SP3", "SP4", "SP5"
        ]

        target_date = request.form.get("target_date")
        old_type = request.form.get("old_type")
        new_type = request.form.get("new_type")
        new_group_priv = request.form.get("new_group_priv")

        # Validate new type
        if new_type and new_type not in VALID_TYPES:
            flash("Invalid lesson type selected.", "danger")
            return redirect(url_for("client_view", client_id=client_id))

        # Validate new group_priv
        if new_group_priv and new_group_priv not in VALID_GROUP_PRIV:
            flash("Invalid Group Priv selected.", "danger")
            return redirect(url_for("client_view", client_id=client_id))

        # Get client name (lessons.client stores the name)
        client_obj = Client.query.get(client_id)
        client_name = client_obj.full_name

        # Perform update
        db.session.execute(
            text("""
                UPDATE lessons
                SET lesson_type = COALESCE(:new_type, lesson_type),
                    group_priv = COALESCE(:new_group_priv, group_priv)
                WHERE client = :client_name
                  AND lesson_date = :target_date
                  AND lesson_type = :old_type
            """),
            {
                "new_type": new_type,
                "new_group_priv": new_group_priv,
                "client_name": client_name,
                "target_date": target_date,
                "old_type": old_type
            }
        )

        db.session.commit()
        return redirect(url_for("client_view", client_id=client_id))



    @app.route('/import_lessons_xlsx', methods=['GET', 'POST'])
    def import_lessons_xlsx():

        # ⭐ GET → show upload page
        if request.method == 'GET':
            return render_template('import_lessons_xlsx.html')

        # ⭐ POST → process file
        file = request.files.get('file')
        if not file:
            return jsonify({"status": "error", "message": "No file uploaded"}), 400

        wb = openpyxl.load_workbook(file)
        ws = wb.active

        # --- Extract header row ---
        headers = [(cell.value.strip() if cell.value else None) for cell in ws[1]]

        # --- Valid Lesson fields ---
        lesson_fields = [col.name for col in Lesson.__table__.columns]

        # --- Map XLSX column index -> Lesson field name ---
        field_map = {}
        for idx, header in enumerate(headers):
            if header in lesson_fields:
                field_map[idx] = header

        inserted = 0
        skipped = 0

        # --- Process each row ---
        for row in ws.iter_rows(min_row=2, values_only=True):
            row_data = {}

            # Map known Lesson fields + normalise blanks
            for idx, value in enumerate(row):
                if idx in field_map:
                    if isinstance(value, str) and value.strip() == "":
                        value = None
                    row_data[field_map[idx]] = value

            # Skip fully empty rows
            if not any(row_data.values()):
                skipped += 1
                continue

            # --- TEXT NORMALISATION ---
            for key, val in row_data.items():
                if isinstance(val, str):
                    row_data[key] = " ".join(val.split())

            # --- REQUIRED FIELDS ---
            required_fields = ["client", "lesson_date"]
            missing = [f for f in required_fields if not row_data.get(f)]
            if missing:
                print(f"SKIPPED ROW — missing required fields {missing} | {row_data}")
                skipped += 1
                continue

            # --- FETCH OR CREATE CLIENT ---
            client_name = row_data["client"]
            client = Client.query.filter_by(full_name=client_name).first()

            if client is None:
                client = Client(full_name=client_name)
                db.session.add(client)
                db.session.flush()  # get client_id without committing

            # --- UPDATE CLIENT AGE/WEIGHT/HEIGHT ---
            client_fields = ["age", "weight_kg", "height_cm"]

            for f in client_fields:
                if f in headers:
                    col_index = headers.index(f)
                    raw_val = row[col_index]

                    # Normalise blanks
                    if isinstance(raw_val, str):
                        raw_val = raw_val.strip()
                        if raw_val == "":
                            raw_val = None

                    # Convert to int if possible
                    if raw_val not in [None, ""]:
                        try:
                            setattr(client, f, int(raw_val))
                        except:
                            print(f"BAD CLIENT VALUE — {f}={raw_val} for {client_name}")

            # --- DATE NORMALISATION ---
            if "lesson_date" in row_data and row_data["lesson_date"]:
                val = row_data["lesson_date"]

                if isinstance(val, (datetime, date)):
                    row_data["lesson_date"] = val.date() if isinstance(val, datetime) else val

                elif isinstance(val, str):
                    try:
                        row_data["lesson_date"] = datetime.strptime(val.strip(), "%d/%m/%Y").date()
                    except ValueError:
                        print(f"BAD DATE FORMAT — {val} | {row_data}")
                        skipped += 1
                        continue

            # --- NUMERIC NORMALISATION ---
            numeric_fields = ["payment", "price_pl", "adjust", "carry_fwd", "balance"]

            for key in numeric_fields:
                if key in row_data:
                    val = row_data[key]

                    if val in [None, "", " ", "None"]:
                        row_data[key] = None
                        continue

                    try:
                        row_data[key] = float(val)
                    except:
                        print(f"BAD NUMERIC VALUE — {key}={val} | forcing to None")
                        row_data[key] = None

            # --- CREATE LESSON ---
            try:
                lesson = Lesson(**row_data)
                db.session.add(lesson)
                inserted += 1
            except Exception as e:
                print(f"ROW FAILED — {e} | {row_data}")
                skipped += 1
                continue

        # --- COMMIT ALL CHANGES ---
        db.session.commit()

        # --- RECALC ---
        try:
            recalc_all_lessons()
        except Exception as e:
            flash(f"Import succeeded but recalc failed: {e}", "error")

        flash(f"Imported {inserted} lessons. Skipped {skipped} rows.", "success")
        return redirect(url_for('other_tools'))


    @app.route("/save_teacher_tags", methods=["POST"])
    def save_teacher_tags():
        data = request.get_json(force=True)
        print("SAVE ROUTE HIT")

        # --- Extract date ---
        date_str = data.get("date")
        if not date_str:
            return jsonify({"status": "error", "message": "Missing date"}), 400

        try:
            lesson_date = datetime.strptime(date_str, "%Y-%m-%d").date()
        except Exception:
            return jsonify({"status": "error", "message": "Invalid date"}), 400

        # --- Extract overrides ---
        overrides = data.get("overrides", {})
        print("RAW OVERRIDES:", overrides)   # 🔍 DEBUG #1
        if not isinstance(overrides, dict):
            return jsonify({"status": "error", "message": "Invalid overrides"}), 400

        # --- Build block-level structure ---
        block_map = {}
        block_meta = {}

        for lesson_id_str, tags in overrides.items():

            # Normalise tags so None/undefined doesn't crash Python
            tags = tags or []   # 🔧 prevents 502 on untick

            try:
                lid = int(lesson_id_str)
            except ValueError:
                continue

            lesson = Lesson.query.get(lid)
            if not lesson:
                continue

            block_key = lesson.time_frame or ""

            block_map.setdefault(block_key, set()).update(tags)

            block_meta[block_key] = {
                "lesson_type": lesson.lesson_type or "",
                "group_priv": lesson.group_priv or ""
            }

        # --- Debug block_map BEFORE saving ---
        print("FINAL BLOCK MAP:", block_map)   # 🔍 DEBUG #2

        # --- Delete existing block tags for this date ---
        LessonBlockTag.query.filter_by(lesson_date=lesson_date).delete()

        # --- Insert new block-level tags ---
        for block_key, tagset in block_map.items():
            meta = block_meta.get(block_key, {})

            row = LessonBlockTag(
                lesson_date=lesson_date,
                time_range=block_key or "",
                lesson_type=meta.get("lesson_type") or "",
                group_priv=meta.get("group_priv") or "",
                teacher_tags=",".join(sorted(tagset))
            )
            db.session.add(row)

        db.session.commit()

        return jsonify({"status": "ok"})



    @app.get('/add_client')
    def add_client_page():
        return render_template('add_client_page.html')


    @app.route("/db-health")
    def db_health():
        try:
            with db.engine.connect() as conn:
                conn.execute(db.text("SELECT 1"))
            return {"status": "ok"}
        except Exception:
            return {"status": "restarting"}, 503


    @app.route("/messages_menu")
    def messages_menu():
        return render_template("messages_menu.html")

    @app.route('/upgrade-items')
    def upgrade_items_list():
        items = UpgradeItem.query.order_by(UpgradeItem.created_at.desc()).all()
        return render_template('upgrade_items_list.html', items=items)


    @app.route('/upgrade-items/add', methods=['POST'])
    def upgrade_items_add():
        title = request.form.get('title')
        notes = request.form.get('notes')

        if not title:
            flash("Title is required.", "danger")
            return redirect(url_for('upgrade_items_list'))

        item = UpgradeItem(title=title, notes=notes)
        db.session.add(item)
        db.session.commit()

        flash("Upgrade item added.", "success")
        return redirect(url_for('upgrade_items_list'))


    @app.route('/upgrade-items/delete/<int:item_id>', methods=['POST'])
    def upgrade_items_delete(item_id):
        item = UpgradeItem.query.get_or_404(item_id)
        db.session.delete(item)
        db.session.commit()

        flash("Upgrade item deleted.", "success")
        return redirect(url_for('upgrade_items_list'))


    @app.route('/save_teacher_clone', methods=['POST'])
    def save_teacher_clone():
        print("ROUTE HIT")   # ← ALWAYS HERE
        data = request.get_json() or {}

        lesson_id = data.get("lesson_id")
        horse = (data.get("horse") or "").strip()
        teacher = (data.get("teacher") or "").strip()
        notes = (data.get("notes") or "").strip()
        selected_date_str = (data.get("selected_date") or "").strip()
        start_time = (data.get("start_time") or "").strip()

        print("PAYLOAD RECEIVED:", data)

        lesson = Lesson.query.get(lesson_id)
        if not lesson:
            return {"error": "Lesson not found"}, 404

        # if start_time missing, fall back to lesson.time_frame
        if not start_time:
            start_time = lesson.time_frame.split(" - ")[0].strip()

        block_key = f"{selected_date_str}_{start_time}_{lesson_id}"


        tb = TeacherBlock(
            date=selected_date_str,
            block_key=block_key,
            horse=horse,
            teacher_name=teacher,
            notes=notes
        )

        db.session.add(tb)
        db.session.commit()

        return {
            "status": "ok",
            "clone": {
                "id": tb.id,
                "date": selected_date_str,
                "block_key": block_key,
                "horse": horse,
                "teacher_name": teacher,
                "notes": notes
            }
        }

    @app.route("/delete_teacher_clone", methods=["POST"])
    def delete_teacher_clone():
        data = request.get_json()
        tb_id = data.get("id")

        if not tb_id:
            return {"error": "Missing id"}, 400

        tb = TeacherBlock.query.get(tb_id)
        if not tb:
            return {"error": "Not found"}, 404

        try:
            db.session.delete(tb)
            db.session.commit()
            return {"status": "deleted"}
        except Exception as e:
            print("DB DELETE ERROR:", e)
            db.session.rollback()
            return {"error": str(e)}, 500


    @app.route("/employeehours/lastweek")
    def employee_last_week():
        acc_id = session.get("account_id")
        if not acc_id:
            return redirect("/employeehours")

        acc = Account.query.get(acc_id)

        # Use the SAME timezone as main week route
        today = datetime.now(ZoneInfo("Australia/Brisbane")).date()

        # This week's Monday
        this_monday = today - timedelta(days=today.weekday())

        # Last week's Monday
        start_of_week = this_monday - timedelta(days=7)
        end_of_week = start_of_week + timedelta(days=6)

        days = []

        for i in range(7):
            d = start_of_week + timedelta(days=i)

            row = (
                EmployeeHours.query
                .join(AccountEmployeeMap, AccountEmployeeMap.account_id == EmployeeHours.account_id)
                .filter(
                    EmployeeHours.account_id == acc_id,
                    EmployeeHours.date == d
                )
                .first()
            )

            # IDENTICAL STATUS LOGIC
            if d > today:
                status = "future"
            elif row and row.sign_in and row.sign_out:
                status = "complete"
            elif row and row.sign_in and not row.sign_out:
                status = "incomplete"
            elif d == today:
                status = "today"
            else:
                status = "incomplete"

            days.append({
                "date": d,
                "status": status
            })

        return render_template(
            "employee_week_view.html",
            days=days,
            today=today,
            acc=acc,
            is_last_week=True
        )

    @app.route("/admin/employees/<int:acc_id>/hours")
    def admin_employee_hours(acc_id):
        acc = Account.query.get_or_404(acc_id)

        today = date.today()
        start_of_week = today - timedelta(days=today.weekday())
        end_of_week = start_of_week + timedelta(days=6)
        current_week = today.isocalendar().week

        rows = (
            EmployeeHours.query
            .filter(
                EmployeeHours.account_id == acc.id,
                EmployeeHours.date >= start_of_week,
                EmployeeHours.date <= end_of_week
            )
            .order_by(EmployeeHours.date.asc())
            .all()
        )

        return render_template(
            "admin_employee_hours_list.html",
            acc=acc,
            rows=rows,
            start_of_week=start_of_week,
            end_of_week=end_of_week,
            current_week=current_week
        )


    @app.route("/admin/edit_hours/<int:row_id>", methods=["GET", "POST"])
    def admin_edit_hours_edit(row_id):
        row = EmployeeHours.query.get_or_404(row_id)
        acc = row.account

        if request.method == "POST":
            def parse_dt(field):
                val = request.form.get(field)
                return datetime.strptime(val, "%Y-%m-%dT%H:%M") if val else None

            row.sign_in = parse_dt("sign_in")
            row.break_start = parse_dt("break_start")
            row.break_end = parse_dt("break_end")
            row.sign_out = parse_dt("sign_out")

            row.corrected = True
            row.corrected_at = datetime.now()

            db.session.commit()

            return redirect(url_for("admin_weekly_summary"))

        return render_template(
            "admin_edit_hours.html",
            acc=acc,
            row=row
        )


    @app.route("/admin/employees/hours/<int:row_id>/edit")
    def admin_edit_hours(row_id):
        row = EmployeeHours.query.get_or_404(row_id)
        acc = Account.query.get(row.account_id)
        return render_template("admin_edit_hours.html", acc=acc, row=row)


    @app.route("/admin/employees/<int:acc_id>/reset_pin", methods=["POST"])
    def admin_reset_pin(acc_id):
        emp = Account.query.get_or_404(acc_id)

        import secrets
        hex_code = secrets.token_hex(3).upper()
        setup_code = f"CW-{hex_code}"

        emp.setup_code = setup_code
        db.session.commit()

        reset_link = f"https://cherbonapp.click/employeehours?code={setup_code}"

        send_sms_clicksend(
            emp.phone,
            f"Your Cherbon Waters login reset code is {setup_code}\n"
            f"Tap to set your PIN:\n{reset_link}",
            app.config["EQUESTRIAN_SENDER"]
        )

        flash(f"SMS sent to {emp.phone}", "success")

        return redirect(url_for("admin_employee_hours", acc_id=acc_id))


    @app.route("/employeehours/day", methods=["GET", "POST"])
    def employeehours_day_view():

        def make_aware(x):
            if x is None:
                return None
            if x.tzinfo is None:
                return datetime(
                    x.year, x.month, x.day,
                    x.hour, x.minute, x.second,
                    tzinfo=ZoneInfo("Australia/Brisbane")
                )
            return x

        acc_id = session.get("account_id")
        if not acc_id:
            return redirect("/employeehours")

        date_str = request.args.get("date")
        if not date_str:
            return "Missing date", 400

        try:
            d = datetime.strptime(date_str, "%Y-%m-%d").date()
        except:
            return "Invalid date", 400

        row = (
            EmployeeHours.query
            .filter(
                EmployeeHours.account_id == acc_id,
                EmployeeHours.date == d
            )
            .first()
        )

        if row:
            row.sign_in = make_aware(row.sign_in)
            row.break_start = make_aware(row.break_start)
            row.break_end = make_aware(row.break_end)
            row.sign_out = make_aware(row.sign_out)

        today = datetime.now(ZoneInfo("Australia/Brisbane")).date()
        is_today = (d == today)

        is_incomplete = (not row) or (not row.sign_in) or (not row.sign_out)
        is_future = d > today
        editable = (not is_future) and (is_today or is_incomplete)

        if request.method == "POST":

            if not editable:
                return "This day is complete and cannot be edited", 403

            if request.form.get("confirmed") == "1":
                action = request.form.get("action")
                time_str = request.form.get("corrected_time") or request.form.get("time")
                notes = request.form.get("notes", "")

                t = datetime.strptime(time_str, "%H:%M").time()
                dt = datetime.combine(d, t, tzinfo=ZoneInfo("Australia/Brisbane"))

                if not row:
                    row = EmployeeHours(account_id=acc_id, date=d)
                    db.session.add(row)

                field_map = {
                    "start": "sign_in",
                    "break_start": "break_start",
                    "break_end": "break_end",
                    "finish": "sign_out"
                }

                field = field_map.get(action)
                if field:
                    setattr(row, field, dt)

                if action == "finish":
                    row.submitted_at = datetime.now(ZoneInfo("Australia/Brisbane"))

                if notes:
                    row.notes = notes

                db.session.commit()
                return redirect(f"/employeehours/day?date={date_str}")

            action = request.form.get("action")
            time_str = request.form.get("time")
            notes = request.form.get("notes", "")

            t = datetime.strptime(time_str, "%H:%M").time()
            dt = datetime.combine(d, t, tzinfo=ZoneInfo("Australia/Brisbane"))

            if not row:
                row = EmployeeHours(account_id=acc_id, date=d)
                db.session.add(row)

            now = datetime.now(ZoneInfo("Australia/Brisbane"))

            if action == "start":
                if dt > now + timedelta(hours=6):
                    return f"Suspicious time: {t.strftime('%I:%M %p')}. Check AM/PM.", 400

                if d < now.date():
                    if dt.time() > time(18, 0):
                        return f"You're signing in for {d.strftime('%A')}. {t.strftime('%I:%M %p')} looks incorrect.", 400

                if t.hour >= 18:
                    alt_hour = (t.hour - 12) if t.hour > 12 else t.hour
                    alt_time = time(alt_hour, t.minute)
                    alt_str = alt_time.strftime("%I:%M %p")
                    alt_24 = alt_time.strftime("%H:%M")
                    message = f"Did you mean {alt_str} instead of {t.strftime('%I:%M %p')}?"
                    return f"{message}::{alt_24}", 200

            if action == "break_start":
                if not row.sign_in:
                    return "You must start work before starting a break.", 400
                if dt <= row.sign_in:
                    return "Break start must be after your start time.", 400

            if action == "break_end":
                if not row.break_start:
                    return "You must start your break before ending it.", 400
                if dt <= row.break_start:
                    return "Break end must be after break start.", 400

            if action == "finish":
                if not row.sign_in:
                    return "You must start work before finishing.", 400

                # ⭐ FIXED: allow up to 18 hours raw shift (handles 6:50 AM → 12:30 AM)
                if dt >= row.sign_in:
                    end_dt = dt
                else:
                    overnight_dt = dt + timedelta(days=1)
                    if overnight_dt <= row.sign_in + timedelta(hours=18):
                        end_dt = overnight_dt
                    else:
                        return "Finish time cannot be before start time.", 400

                shift_seconds = (end_dt - row.sign_in).total_seconds()

                break_seconds = 0
                if row.break_start and row.break_end:
                    break_seconds = (row.break_end - row.break_start).total_seconds()

                paid_seconds = shift_seconds - break_seconds

                hours = paid_seconds / 3600
                hours_str = f"{int(hours)}h {int((hours % 1) * 60)}m"

                return f"CONFIRM_SHIFT::{t.strftime('%I:%M %p')}::{hours_str}", 200

            field_map = {
                "start": "sign_in",
                "break_start": "break_start",
                "break_end": "break_end",
                "finish": "sign_out"
            }

            field = field_map.get(action)
            if field:
                setattr(row, field, dt)

            if action == "finish":
                row.submitted_at = datetime.now(ZoneInfo("Australia/Brisbane"))

            if notes:
                row.notes = notes

            db.session.commit()
            return redirect(f"/employeehours/day?date={date_str}")

        return render_template(
            "employee_day_view.html",
            date=d,
            row=row,
            editable=editable,
            is_today=is_today,
            is_incomplete=is_incomplete,
            is_future=is_future
        )





    @app.route("/employeehours/login", methods=["POST"])
    def employeehours_login():
        pin = request.form.get("pin", "").strip()

        if not pin or not pin.isdigit() or len(pin) != 6:
            return {"error": "Invalid PIN format"}, 400

        from werkzeug.security import check_password_hash

        # Find STAFF account by PIN hash
        acc = None
        for a in Account.query.filter(Account.pin_hash.isnot(None)).all():
            if a.pin_hash and check_password_hash(a.pin_hash, pin):
                acc = a
                break

        if not acc:
            return {"error": "Incorrect PIN"}, 400

        # BLOCK INACTIVE STAFF
        if not acc.active:
            return {"error": "Inactive staff member"}, 403

        # Check lockout
        now = datetime.now()
        if acc.locked_until and acc.locked_until > now:
            remaining = int((acc.locked_until - now).total_seconds() // 60)
            return {"error": f"Account locked. Try again in {remaining} minutes."}, 403

        # Reset failures
        acc.pin_failures = 0
        acc.locked_until = None
        db.session.commit()

        # Start session
        session["account_id"] = acc.id

        return {"status": "ok"}



    @app.route("/admin/employees/<int:acc_id>/unlock", methods=["POST"])
    def admin_unlock_employee(acc_id):
        acc = Account.query.get_or_404(acc_id)

        acc.pin_failures = 0
        acc.locked_until = None

        db.session.commit()

        return {"status": "ok"}

    @app.route("/admin/employees/<int:acc_id>/force_logout", methods=["POST"])
    def admin_force_logout(acc_id):
        # If the account is currently logged in, remove their session
        if session.get("account_id") == acc_id:
            session.pop("account_id", None)

        return {"status": "ok"}

    @app.route("/admin/lockouts/clear", methods=["POST"])
    def admin_clear_all_lockouts():
        accounts = Account.query.all()
        for acc in accounts:
            acc.pin_failures = 0
            acc.locked_until = None

        db.session.commit()
        return {"status": "ok"}


    @app.route("/admin/lockouts")
    def admin_lockouts():
        locked = Account.query.filter(Account.locked_until != None).all()
        return render_template("admin_lockouts.html", locked=locked)


    @app.route("/admin/weekly_summary")
    def admin_weekly_summary():
        today = date.today()

        # -----------------------------
        # FY + WEEK DETECTION (FIXED)
        # -----------------------------
        fy_param = request.args.get("fy", None)
        week_param = request.args.get("week", None)

        monday = today - timedelta(days=today.weekday())
        week_end = monday + timedelta(days=6)

        current_fy = week_end.year if week_end >= date(week_end.year, 7, 1) else week_end.year - 1
        fy = int(fy_param) if fy_param else current_fy

        weeks = build_fy_weeks(fy)

        if week_param:
            week_num = int(week_param)
        else:
            found = False
            for w in weeks:
                if w["start"] <= today <= w["end"]:
                    week_num = w["week_number"]
                    found = True
                    break
            if not found:
                week_num = 1

        if week_num < 1:
            week_num = 1
        if week_num > len(weeks):
            week_num = len(weeks)

        selected = weeks[week_num - 1]
        start_of_week = selected["start"]
        end_of_week = selected["end"]

        fy_years = [fy - 1, fy, fy + 1]

        # -----------------------------
        # ACCOUNT WEEKLY SUMMARY
        # -----------------------------
        accounts = (
            Account.query
            .filter(
                Account.role == "staff",
                Account.active == True
            )
            .order_by(Account.full_name.asc())
            .all()
        )
        summary = []

        for acc in accounts:
            week_rows = []
            running_total = timedelta()

            for i in range(7):
                day = start_of_week + timedelta(days=i)

                # FIXED: correct join + correct employee_id mapping
                row = (
                    EmployeeHours.query
                    .filter(
                        EmployeeHours.account_id == acc.id,
                        EmployeeHours.date == day
                    )
                    .first()
                )


                if row:
                    work = timedelta()
                    if row.sign_in and row.sign_out:
                        sign_in = row.sign_in
                        sign_out = row.sign_out

                        if sign_out < sign_in:
                            sign_out = sign_out + timedelta(days=1)

                        work = sign_out - sign_in

                    brk = timedelta()
                    if row.break_start and row.break_end:
                        brk = row.break_end - row.break_start

                    net = work - brk
                    running_total += net
                else:
                    work = brk = net = None

                week_rows.append({
                    "date": day,
                    "row": row,
                    "work": work,
                    "break": brk,
                    "net": net,
                    "running_total": running_total
                })

            summary.append({
                "acc": acc,
                "week_rows": week_rows,
                "week_total": running_total
            })

        return render_template(
            "admin_weekly_summary.html",
            summary=summary,
            weeks=weeks,
            fy=fy,
            fy_years=fy_years,
            selected_week=week_num,
            start_of_week=start_of_week,
            end_of_week=end_of_week
        )

    @app.route("/employeehours/summary")
    def employee_weekly_summary():
        acc_id = session.get("account_id")
        if not acc_id:
            return redirect("/employeehours")

        acc = Account.query.get(acc_id)

        # Determine current week (Mon–Sun)
        today = date.today()
        start_of_week = today - timedelta(days=today.weekday())
        end_of_week = start_of_week + timedelta(days=6)

        # Load rows using ACCOUNT → EMPLOYEE mapping
        rows = (
            EmployeeHours.query
            .filter(
                EmployeeHours.account_id == acc.id,
                EmployeeHours.date >= start_of_week,
                EmployeeHours.date <= end_of_week
            )
            .order_by(EmployeeHours.date.asc())
            .all()
        )

        # Calculate totals
        total_work = timedelta()
        total_break = timedelta()

        for r in rows:
            if r.sign_in and r.sign_out:
                sign_in = r.sign_in
                sign_out = r.sign_out

                # Midnight rollover
                if sign_out < sign_in:
                    sign_out = sign_out + timedelta(days=1)

                total_work += (sign_out - sign_in)

            if r.break_start and r.break_end:
                total_break += (r.break_end - r.break_start)

        net_hours = total_work - total_break

        return render_template(
            "employee_weekly_summary.html",
            acc=acc,
            rows=rows,
            start_of_week=start_of_week,
            end_of_week=end_of_week,
            total_work=total_work,
            total_break=total_break,
            net_hours=net_hours
        )



    @app.route("/employeehours/action/<action>/<date>", methods=["POST"])
    def employee_action(action, date):
        if "account_id" not in session:
            return redirect("/employeehours")

        acc_id = session["account_id"]
        d = datetime.strptime(date, "%Y-%m-%d").date()

        row = (
            EmployeeHours.query
            .filter(
                EmployeeHours.account_id == acc_id,
                EmployeeHours.date == d
            )
            .first()
        )

        if not row:
            row = EmployeeHours(account_id=acc_id, date=d)
            db.session.add(row)

        time_str = request.form.get("time")
        notes = request.form.get("notes", "")

        t = datetime.strptime(time_str, "%H:%M").time()
        dt = datetime.combine(d, t)

        field_map = {
            "start": "sign_in",
            "break_start": "break_start",
            "break_end": "break_end",
            "finish": "sign_out"
        }

        field = field_map.get(action)
        if field:
            setattr(row, field, dt)

        if notes:
            row.notes = notes

        db.session.commit()
        return redirect("/employeehours/week")

    @app.route("/admin/employees/deactivate/<int:acc_id>", methods=["POST"])
    def admin_deactivate_employee(acc_id):
        acc = Account.query.get(acc_id)
        if acc:
            acc.active = False
            db.session.commit()
        return {"status": "ok"}


    # -------------------------------
    # ADMIN: EMPLOYEE MANAGEMENT
    # -------------------------------

    @app.route("/admin/employeehours")
    def admin_employee_hours_list():
        employees = (
            Account.query
            .filter_by(role="staff")
            .order_by(Account.full_name.asc())
            .all()
        )
        return render_template("admin_employees.html", employees=employees)


    @app.route("/admin/employees")
    def admin_employees():
        employees = (
            Account.query
            .filter(
                Account.role == "staff",
                Account.active == True
            )
            .order_by(Account.full_name.asc())
            .all()
        )
        return render_template("admin_employees.html", employees=employees)

    @app.route("/admin/employees/add", methods=["GET", "POST"])
    def admin_add_employee():
        if request.method == "POST":
            full_name = request.form["full_name"].strip()
            phone = request.form["phone"].strip()

            acc = Account(
                full_name=full_name,
                phone=phone,
                role="staff",
                active=True
            )

            db.session.add(acc)
            db.session.commit()
            # Add
            flash("Employee added.", "success")
            return redirect(url_for("admin_employee_hours_list"))

        return render_template("admin_employee_add.html")


    @app.route("/admin/employees/<int:acc_id>/edit", methods=["GET", "POST"])
    def admin_edit_employee(acc_id):
        acc = Account.query.get_or_404(acc_id)

        if request.method == "POST":
            acc.full_name = request.form.get("full_name", "").strip()
            acc.phone = request.form.get("phone", "").strip()
            acc.role = request.form.get("role", "").strip()
            acc.active = True if request.form.get("active") == "on" else False

            db.session.commit()
            # Add
            flash("Employee added.", "success")
            return redirect(url_for("admin_employee_hours_list"))

        return render_template("admin_employee_edit.html", acc=acc)

    @app.route("/admin/employees/<int:acc_id>/delete", methods=["POST"])
    def admin_delete_employee(acc_id):
        acc = Account.query.get_or_404(acc_id)

        # Soft delete — keep hours history
        acc.active = False
        acc.setup_code = None
        acc.pin_hash = None

        db.session.commit()

        # Delete
        flash("Employee deactivated.", "info")
        return redirect(url_for("admin_employee_hours_list"))

    @app.route("/employeehours/week")
    def employee_week_view():
        acc_id = session.get("account_id")
        if not acc_id:
            return redirect("/employeehours")

        acc = Account.query.get(acc_id)  # ⭐ load account for welcome message

        today = datetime.now(ZoneInfo("Australia/Brisbane")).date()
        start_of_week = today - timedelta(days=today.weekday())
        days = []

        for i in range(7):
            d = start_of_week + timedelta(days=i)

            row = (
                EmployeeHours.query
                .filter(
                    EmployeeHours.account_id == acc_id,
                    EmployeeHours.date == d
                )
                .first()
            )

            if d > today:
                status = "future"
            elif row and row.sign_in and row.sign_out:
                status = "complete"
            elif row and row.sign_in and not row.sign_out:
                status = "incomplete"
            elif d == today:
                status = "today"
            else:
                status = "incomplete"

            days.append({
                "date": d,
                "status": status
            })

        return render_template(
            "employee_week_view.html",
            days=days,
            today=today,
            acc=acc,
            is_last_week=False
        )


    @app.route("/employeehours/action/start", methods=["POST"])
    def action_start_work():
        acc_id = session.get("account_id")
        if not acc_id:
            return jsonify({"error": "Not logged in"}), 401

        date_raw = request.form.get("date")
        time_raw = request.form.get("time")

        selected_date = datetime.strptime(date_raw, "%Y-%m-%d").date()
        selected_dt = parse_dt(time_raw)

        # Load row using ACCOUNT → EMPLOYEE mapping
        row = (
            EmployeeHours.query
            .filter(
                EmployeeHours.account_id == acc_id,
                EmployeeHours.date == selected_date
            )
            .first()
        )

        # 🔒 BLOCK IF DAY COMPLETE
        if row and row.sign_out:
            return jsonify({"error": "Day is complete and cannot be edited"}), 403

        # Must be same day
        if selected_dt.date() != selected_date:
            return jsonify({"error": "Start Work must be on the same day"}), 400

        # Cannot start in future
        if selected_dt > datetime.now():
            return jsonify({"error": "Cannot start work in the future"}), 400

        # Create row if missing (correct employee_id)
        if not row:
            emp_id = (
                AccountEmployeeMap.query
                .filter_by(account_id=acc_id)
                .first()
            ).employee_id

            row = EmployeeHours(account_id=acc_id, date=selected_date)
            db.session.add(row)

        # Already started?
        if row.sign_in:
            return jsonify({"error": "Start Work already recorded"}), 400

        row.sign_in = selected_dt
        db.session.commit()

        return jsonify({"status": "ok"})


    @app.route("/employeehours/action/break_start", methods=["POST"])
    def action_break_start():
        acc_id = session.get("account_id")
        if not acc_id:
            return jsonify({"error": "Not logged in"}), 401

        date_raw = request.form.get("date")
        time_raw = request.form.get("time")

        selected_date = datetime.strptime(date_raw, "%Y-%m-%d").date()
        selected_dt = parse_dt(time_raw)

        # Load row using ACCOUNT → EMPLOYEE mapping
        row = (
            EmployeeHours.query
            .filter(
                EmployeeHours.account_id == acc_id,
                EmployeeHours.date == selected_date
            )
            .first()
        )

        # 🔒 BLOCK IF DAY COMPLETE
        if row and row.sign_out:
            return jsonify({"error": "Day is complete and cannot be edited"}), 403

        # Must be same day
        if selected_dt.date() != selected_date:
            return jsonify({"error": "Break Start must be on the same day"}), 400

        # Cannot start break in future
        if selected_dt > datetime.now():
            return jsonify({"error": "Cannot start break in the future"}), 400

        # Create row if missing (correct employee_id)
        if not row:
            emp_id = (
                AccountEmployeeMap.query
                .filter_by(account_id=acc_id)
                .first()
            ).employee_id

            row = EmployeeHours(account_id=acc_id, date=selected_date)
            db.session.add(row)

        # Must have sign-in first
        if not row.sign_in:
            return jsonify({"error": "Cannot start break before starting work"}), 400

        # Already on break?
        if row.break_start and not row.break_end:
            return jsonify({"error": "Break already started"}), 400

        row.break_start = selected_dt
        row.break_end = None
        db.session.commit()

        return jsonify({"status": "ok"})


    @app.route("/employeehours/action/break_end", methods=["POST"])
    def action_break_end():
        acc_id = session.get("account_id")
        if not acc_id:
            return jsonify({"error": "Not logged in"}), 401

        date_raw = request.form.get("date")
        time_raw = request.form.get("time")

        selected_date = datetime.strptime(date_raw, "%Y-%m-%d").date()
        selected_dt = parse_dt(time_raw)

        # Load row using ACCOUNT → EMPLOYEE mapping
        row = (
            EmployeeHours.query
            .filter(
                EmployeeHours.account_id == acc_id,
                EmployeeHours.date == selected_date
            )
            .first()
        )

        # 🔒 BLOCK IF DAY COMPLETE
        if row and row.sign_out:
            return jsonify({"error": "Day is complete and cannot be edited"}), 403

        # Must be same day
        if selected_dt.date() != selected_date:
            return jsonify({"error": "Break End must be on the same day"}), 400

        # Cannot end break in future
        if selected_dt > datetime.now():
            return jsonify({"error": "Cannot end break in the future"}), 400

        # Must have a row
        if not row:
            return jsonify({"error": "Cannot end break before starting work"}), 400

        # Must have break start
        if not row.break_start:
            return jsonify({"error": "Cannot end break before starting break"}), 400

        # Already ended?
        if row.break_end:
            return jsonify({"error": "Break End already recorded"}), 400

        # Break end must be after break start
        if selected_dt < row.break_start:
            return jsonify({"error": "Break End cannot be before Break Start"}), 400

        row.break_end = selected_dt
        db.session.commit()

        return jsonify({"status": "ok"})

    @app.route("/employeehours/action/finish", methods=["POST"])
    def action_finish_work():
        acc_id = session.get("account_id")
        if not acc_id:
            return jsonify({"error": "Not logged in"}), 401

        date_raw = request.form.get("date")
        time_raw = request.form.get("time")

        selected_date = datetime.strptime(date_raw, "%Y-%m-%d").date()
        selected_dt = parse_dt(time_raw)

        # Load row using ACCOUNT → EMPLOYEE mapping
        row = (
            EmployeeHours.query
            .filter(
                EmployeeHours.account_id == acc_id,
                EmployeeHours.date == selected_date
            )
            .first()
        )

        # 🔒 BLOCK IF DAY COMPLETE
        if row and row.sign_out:
            return jsonify({"error": "Day is complete and cannot be edited"}), 403

        # Must be same day
        if selected_dt.date() != selected_date:
            return jsonify({"error": "Finish must be on the same day"}), 400

        # Cannot finish in future
        if selected_dt > datetime.now():
            return jsonify({"error": "Cannot finish work in the future"}), 400

        # Create row if missing (correct employee_id)
        if not row:
            emp_id = (
                AccountEmployeeMap.query
                .filter_by(account_id=acc_id)
                .first()
            ).employee_id

            row = EmployeeHours(account_id=acc_id, date=selected_date)
            db.session.add(row)

        # Must have sign-in first
        if not row.sign_in:
            return jsonify({"error": "Cannot finish before starting work"}), 400

        # Handle midnight rollover
        if selected_dt >= row.sign_in:
            end_dt = selected_dt
        else:
            overnight_dt = selected_dt + timedelta(days=1)
            if overnight_dt <= row.sign_in + timedelta(hours=16):
                end_dt = overnight_dt
            else:
                return jsonify({"error": "Finish time cannot be before start time"}), 400

        row.sign_out = end_dt
        row.submitted_at = datetime.now(ZoneInfo("Australia/Brisbane"))
        db.session.commit()

        return jsonify({"status": "ok"})


    @app.route("/employeehours/day/<string:day>")
    def employee_day_view(day):
        acc_id = session.get("account_id")
        if not acc_id:
            return redirect("/employeehours")

        try:
            selected_date = datetime.strptime(day, "%Y-%m-%d").date()
        except:
            return "Invalid date", 400

        # Load ACCOUNT for welcome message
        acc = Account.query.get(acc_id)

        # Load row using ACCOUNT ID (DB column still "employee_id")
        row = EmployeeHours.query.filter_by(account_id=acc_id, date=selected_date).first()

        # Strip timezone for HTML <input type="time">
        def clean_time(dt):
            if not dt:
                return None
            return dt.replace(tzinfo=None)

        if row:
            row.sign_in = clean_time(row.sign_in)
            row.break_start = clean_time(row.break_start)
            row.break_end = clean_time(row.break_end)
            row.sign_out = clean_time(row.sign_out)

        return render_template(
            "employee_day_view.html",
            date=selected_date,
            acc=acc,
            row=row
        )

    @app.route("/admin/employees/<int:acc_id>/setup_qr")
    def admin_employee_setup_qr(acc_id):
        acc = Account.query.get_or_404(acc_id)

        if not acc.setup_code:
            return "No setup code. Reset PIN first.", 400

        setup_url = f"https://cherbonapp.click/employeehours/setup?code={acc.setup_code}"

        import qrcode
        import base64
        from io import BytesIO

        img = qrcode.make(setup_url)
        buf = BytesIO()
        img.save(buf, format="PNG")
        qr_b64 = base64.b64encode(buf.getvalue()).decode()

        return render_template(
            "admin_employee_setup_qr.html",
            acc=acc,
            setup_url=setup_url,
            qr_b64=qr_b64
        )

    @app.route("/employeehours/setup", methods=["GET", "POST"])
    def employeehours_setup():
        code = request.args.get("code") if request.method == "GET" else request.form.get("code")
        if not code:
            return "Missing setup code", 400

        acc = Account.query.filter_by(setup_code=code).first()
        if not acc:
            return "Invalid or expired setup code", 400

        if request.method == "POST":
            pin = request.form.get("pin", "")
            confirm = request.form.get("confirm", "")

            # PIN rules
            if len(pin) != 6 or not pin.isdigit():
                return "PIN must be exactly 6 digits", 400

            if pin != confirm:
                return "PINs do not match", 400

            # No sequences
            if pin in ("012345", "123456", "234567", "345678", "456789"):
                return "PIN cannot be a sequence", 400

            # No repeats
            if len(set(pin)) == 1:
                return "PIN cannot be repeating digits", 400

            # Hash + save
            from werkzeug.security import generate_password_hash
            acc.pin_hash = generate_password_hash(pin)
            acc.setup_code = None  # one-time use
            acc.pin_failures = 0
            acc.locked_until = None

            db.session.commit()

            return redirect("/employeehours")

        return render_template("employee_setup.html", acc=acc, code=code)


    @app.route("/employeehours")
    def employeehours_login_page():
        # Already logged in → go to week view
        if "account_id" in session:
            return redirect("/employeehours/week")

        # If a setup code is in the URL → go to setup page
        code = request.args.get("code")
        if code:
            return redirect(url_for("employeehours_setup", code=code))

        # Otherwise show PIN login page
        return render_template("employee_pin_login.html")

    @app.route("/admin/corrections")
    def admin_corrections():
        rows = EmployeeHours.query.filter(
            EmployeeHours.corrected == True
        ).order_by(EmployeeHours.corrected_at.desc()).all()

        return render_template("admin_corrections.html", rows=rows)

    @app.route("/employees")
    def employees_home():
        employees = Account.query.order_by(Account.full_name).all()
        return render_template("employees_home.html", employees=employees)

    @app.route("/admin/employeehours/day")
    def admin_day_redirect():
        acc_id = request.args.get("acc_id")
        date = request.args.get("date")
        return redirect(f"/admin/employeehours/day/{date}/{acc_id}")

    @app.route("/admin/employees/hours/create_missing", methods=["POST"])
    def admin_create_missing_day():
        acc_id = int(request.form["acc_id"])
        date_str = request.form["date"]

        try:
            d = datetime.strptime(date_str, "%Y-%m-%d").date()
        except:
            return "Invalid date", 400

        # Check if row already exists
        row = (
                EmployeeHours.query
                .join(AccountEmployeeMap, AccountEmployeeMap.employee_id == EmployeeHours.employee_id)
                .filter(
                        AccountEmployeeMap.account_id == acc_id,
                        EmployeeHours.date == d
                )
                .first()
        )

        if not row:
            # Need the employee_id from the mapping table
            emp_id = (
                    AccountEmployeeMap.query
                    .filter_by(account_id=acc_id)
                    .first()
            ).employee_id

            row = EmployeeHours(employee_id=emp_id, date=d)
            db.session.add(row)
            db.session.commit()

        return redirect(f"/admin/employeehours/day/{d}/{acc_id}")


    @app.route("/admin/employees/<int:acc_id>/yearly_summary")
    def admin_employee_yearly_summary(acc_id):
        acc = Account.query.get_or_404(acc_id)

        # Convert timedelta → decimal hours
        def to_decimal_hours(td):
            return round(td.total_seconds() / 3600, 2)

        # Determine FY
        fy_param = request.args.get("fy")
        today = date.today()

        monday = today - timedelta(days=today.weekday())
        week_end = monday + timedelta(days=6)
        current_fy = week_end.year if week_end >= date(week_end.year, 7, 1) else week_end.year - 1

        fy = int(fy_param) if fy_param else current_fy

        # Build FY weeks
        weeks = build_fy_weeks(fy)

        yearly_rows = []
        yearly_total = timedelta()

        for w in weeks:
            start_of_week = w["start"]
            end_of_week = w["end"]

            rows = (
                EmployeeHours.query
                .filter(
                    EmployeeHours.account_id == acc.id,
                    EmployeeHours.date >= start_of_week,
                    EmployeeHours.date <= end_of_week
                )
                .order_by(EmployeeHours.date.asc())
                .all()
            )

            week_work = timedelta()
            week_break = timedelta()

            for r in rows:
                if r.sign_in and r.sign_out:
                    sign_in = r.sign_in
                    sign_out = r.sign_out

                    # Midnight rollover
                    if sign_out < sign_in:
                        sign_out = sign_out + timedelta(days=1)

                    week_work += (sign_out - sign_in)

                if r.break_start and r.break_end:
                    week_break += (r.break_end - r.break_start)

            net = week_work - week_break
            yearly_total += net

            yearly_rows.append({
                "week_number": w["week_number"],
                "start": start_of_week,
                "end": end_of_week,
                "work": to_decimal_hours(week_work),
                "break": to_decimal_hours(week_break),
                "net": to_decimal_hours(net)
            })

        return render_template(
            "admin_employee_yearly_summary.html",
            acc=acc,
            fy=fy,
            weeks=weeks,
            yearly_rows=yearly_rows,
            yearly_total=to_decimal_hours(yearly_total)
        )



    @app.route("/admin/yearly/all")
    def admin_yearly_all():
        employees = (
            Account.query
            .filter(
                Account.role == "staff",
                Account.active == True
            )
            .order_by(Account.full_name)
            .all()
        )

        return render_template("admin_yearly_all.html", employees=employees)


    @app.route("/admin/employees/<int:acc_id>/yearly_summary.txt")
    def admin_employee_yearly_summary_txt(acc_id):
        acc = Account.query.get_or_404(acc_id)

        def to_decimal_hours(td):
            return round(td.total_seconds() / 3600, 2)

        fy_param = request.args.get("fy")
        today = date.today()

        monday = today - timedelta(days=today.weekday())
        week_end = monday + timedelta(days=6)
        current_fy = week_end.year if week_end >= date(week_end.year, 7, 1) else week_end.year - 1

        fy = int(fy_param) if fy_param else current_fy

        weeks = build_fy_weeks(fy)

        lines = []
        yearly_total = timedelta()

        lines.append(f"Yearly Summary for {acc.full_name} — FY {fy}")
        lines.append("--------------------------------------------------")
        lines.append("Week | Start      | End        | Work  | Break | Net")

        for w in weeks:
            start_of_week = w["start"]
            end_of_week = w["end"]

            rows = (
                EmployeeHours.query
                .filter(
                    EmployeeHours.account_id == acc.id,
                    EmployeeHours.date >= start_of_week,
                    EmployeeHours.date <= end_of_week
                )
                .order_by(EmployeeHours.date.asc())
                .all()
            )

            week_work = timedelta()
            week_break = timedelta()

            for r in rows:
                if r.sign_in and r.sign_out:
                    sign_in = r.sign_in
                    sign_out = r.sign_out

                    if sign_out < sign_in:
                        sign_out = sign_out + timedelta(days=1)

                    week_work += (sign_out - sign_in)

                if r.break_start and r.break_end:
                    week_break += (r.break_end - r.break_start)

            net = week_work - week_break
            yearly_total += net

            lines.append(
                f"{w['week_number']:>4} | "
                f"{start_of_week} | "
                f"{end_of_week} | "
                f"{to_decimal_hours(week_work):>5} | "
                f"{to_decimal_hours(week_break):>5} | "
                f"{to_decimal_hours(net):>5}"
            )

        lines.append("--------------------------------------------------")
        lines.append(f"TOTAL NET HOURS: {to_decimal_hours(yearly_total)}")

        txt_data = "\n".join(lines)

        return Response(
            txt_data,
            mimetype="text/plain",
            headers={
                "Content-Disposition": f"attachment; filename=yearly_summary_{acc.id}_FY{fy}.txt"
            }
        )





    # -------------------------------
    # END: EMPLOYEE HOURS 
    # -------------------------------



    @app.route("/mark_cancelled", methods=["POST"])
    def mark_cancelled():
        data = request.get_json()
        course = data["course"]
        name = data["name"]
        cancelled = data["cancelled"]

        sub = CourseFormSubmission.query.filter_by(
            current_course=course,
            rider_name=name
        ).first()

        if sub:
            sub.cancelled = cancelled
            db.session.commit()

        return jsonify(success=True)


    @app.route("/other_tools")
    def other_tools():
        return render_template("other_tools.html")

    @app.route('/nuke_aws_backups', methods=['POST'])
    def nuke_aws_backups():
        import boto3
        from flask import request, jsonify, current_app, flash
        from werkzeug.security import check_password_hash

        data = request.get_json() or {}
        confirm_phrase = data.get('confirm_phrase', '')
        admin_password = data.get('admin_password', '')

        # 1) Validate phrase
        if confirm_phrase != "DELETE EVERYTHING FOREVER":
            return jsonify({"status": "error", "message": "Invalid confirmation phrase"}), 400

        # 2) Validate admin password
        admin_user = Users.query.filter_by(username='steve').first()
        if not admin_user or not check_password_hash(admin_user.password_hash, admin_password):
            return jsonify({"status": "error", "message": "Invalid admin credentials"}), 403

        # 3) Log the event
        current_app.logger.warning("NUKE AWS BACKUPS triggered by %s", admin_user.username)

        # 4) AWS RDS client
        rds = boto3.client('rds', region_name='ap-southeast-2')

        # *** IMPORTANT ***
        db_identifier = "cherboneq"

        # 5) Set retention to 0 (kills PITR + future automated backups)
        try:
            rds.modify_db_instance(
                DBInstanceIdentifier=db_identifier,
                BackupRetentionPeriod=0,
                ApplyImmediately=True
            )
            current_app.logger.warning("Backup retention set to 0 for %s", db_identifier)
        except Exception as e:
            current_app.logger.error("Error setting retention to 0: %s", e)

        # 6) Delete ALL manual snapshots
        try:
            manual_snaps = rds.describe_db_snapshots(
                DBInstanceIdentifier=db_identifier,
                SnapshotType='manual'
            )['DBSnapshots']

            for snap in manual_snaps:
                snap_id = snap['DBSnapshotIdentifier']
                current_app.logger.warning("Deleting manual snapshot: %s", snap_id)
                rds.delete_db_snapshot(DBSnapshotIdentifier=snap_id)

        except Exception as e:
            current_app.logger.error("Error deleting manual snapshots: %s", e)

        # 7) Delete ALL automated snapshots
        try:
            auto_snaps = rds.describe_db_snapshots(
                DBInstanceIdentifier=db_identifier,
                SnapshotType='automated'
            )['DBSnapshots']

            for snap in auto_snaps:
                snap_id = snap['DBSnapshotIdentifier']
                current_app.logger.warning("Deleting automated snapshot: %s", snap_id)
                rds.delete_db_snapshot(DBSnapshotIdentifier=snap_id)

        except Exception as e:
            current_app.logger.error("Error deleting automated snapshots: %s", e)

        flash("AWS backups, snapshots, and PITR logs scheduled for deletion.", "warning")
        return jsonify({"status": "ok"})


    @app.route("/bulk_update_lessons", methods=["POST"])
    def bulk_update_lessons():
        data = request.get_json() or {}
        updates = data.get("updates", [])

        if not isinstance(updates, list):
            return jsonify({"status": "error", "message": "Invalid payload"}), 400

        try:
            for item in updates:
                lesson_id = item.get("lesson_id")
                if not lesson_id:
                    continue

                lesson = Lesson.query.get(int(lesson_id))
                if not lesson:
                    continue

                # Update lesson fields
                lesson.attendance = item.get("attendance", "")
                lesson.payment    = parse_money(item.get("payment", "0"))
                lesson.price_pl   = parse_money(item.get("price_pl", "0"))
                lesson.adjust     = parse_money(item.get("adjust", "0"))

                # Update CLIENT notes
                client = Client.query.filter_by(full_name=lesson.client).first()
                if client:
                    client.notes = item.get("notes", "")

            import time
            start = time.time()
            db.session.commit()
            print("COMMIT TIME:", time.time() - start)

            return jsonify({"status": "ok"}), 200

        except Exception as e:
            db.session.rollback()
            print("Bulk update error:", e)
            return jsonify({"status": "error", "message": str(e)}), 500


    @app.post("/bulk_delete_day")
    def bulk_delete_day():
        # Reset poisoned session
        db.session.rollback()

        cutoff = request.form.get("cutoff_date")
        gp = request.form.get("group_priv")
        client_name = request.args.get("client")

        if not cutoff:
            return {"status": "error", "message": "Missing cutoff_date"}

        from datetime import datetime
        cutoff_date = datetime.strptime(cutoff, "%Y-%m-%d").date()

        db.session.execute(text("""
            DELETE FROM lessons
            WHERE client = :cname
            AND lesson_date = :cut
            AND group_priv = :gp
        """), {"cname": client_name, "cut": cutoff_date, "gp": gp})

        db.session.commit()

        return redirect(url_for("client_view", client=client_name))

    @app.route("/mark_contacted", methods=["POST"])
    def mark_contacted():
        data = request.json
        course = data["course"]
        name = data["name"]
        contacted = data["contacted"]

        record = MissingContact.query.filter_by(course=course, rider=name).first()
        if not record:
            record = MissingContact(course=course, rider=name)
            db.session.add(record)

        record.contacted = contacted
        db.session.commit()

        return "OK"


    @app.route('/enquiries')
    def enquiries_home():
        return render_template('enquiries_home.html')

    @app.route('/admin/wedding_template')
    def wedding_template():
        fields = WeddingTemplateField.query.order_by(
            WeddingTemplateField.field_order.asc()
        ).all()

        return render_template(
            'wedding_template.html',
            fields=fields
        )

    @app.route('/admin/wedding/<int:wedding_id>')
    def wedding_details_hub(wedding_id):
        wedding = Wedding.query.get_or_404(wedding_id)

        # -----------------------------------------
        # GET CURRENT EMPLOYEE + ROLE
        # -----------------------------------------
        employee = get_current_employee()
        role = get_employee_role(employee)

        # -----------------------------------------
        # ROLE-BASED DETAIL FILTERING
        # -----------------------------------------
        if role == 'admin':
            details = WeddingDetail.query.filter_by(
                wedding_id=wedding_id
            ).order_by(WeddingDetail.order.asc()).all()

        elif role == 'coordinator':
            details = WeddingDetail.query.filter(
                WeddingDetail.wedding_id == wedding_id,
                WeddingDetail.coordinator_visible == True
            ).order_by(WeddingDetail.order.asc()).all()

        else:  # staff
            details = WeddingDetail.query.filter(
                WeddingDetail.wedding_id == wedding_id,
                WeddingDetail.staff_visible == True
            ).order_by(WeddingDetail.order.asc()).all()

        # -----------------------------------------
        # ROLE-BASED TASK FILTERING
        # -----------------------------------------
        if role == 'admin':
            tasks = WeddingTask.query.filter_by(
                wedding_id=wedding_id
            ).order_by(WeddingTask.order.asc()).all()

        elif role == 'coordinator':
            tasks = WeddingTask.query.filter(
                WeddingTask.wedding_id == wedding_id,
                WeddingTask.task_type.in_(['admin', 'coordinator'])
            ).order_by(WeddingTask.order.asc()).all()

        else:  # staff
            tasks = WeddingTask.query.filter(
                WeddingTask.wedding_id == wedding_id,
                WeddingTask.task_type == 'staff'
            ).order_by(WeddingTask.order.asc()).all()

        # -----------------------------------------
        # STAFF LIST (always admin-only)
        # -----------------------------------------
        staff = WeddingStaff.query.filter_by(
            wedding_id=wedding_id
        ).all()

        # -----------------------------------------
        # EMPLOYEES LIST (admin-only)
        # -----------------------------------------
        employees = Employee.query.order_by(Employee.full_name.asc()).all()

        return render_template(
            'wedding_details_hub.html',
            wedding=wedding,
            details=details,
            tasks=tasks,
            staff=staff,
            employees=employees,
            role=role
        )

    @app.route('/admin/wedding_detail/<int:detail_id>/update', methods=['POST'])
    def wedding_detail_update(detail_id):
        detail = WeddingDetail.query.get_or_404(detail_id)

        # Checkbox handling
        if detail.field_type == 'checkbox':
            value = 'on' if request.form.get('value') else 'off'
        else:
            value = request.form.get('value')

        detail.value = value
        db.session.commit()

        return redirect(url_for('wedding_details_hub', wedding_id=detail.wedding_id))

    @app.route('/admin/wedding_task/<int:task_id>/update', methods=['POST'])
    def wedding_task_update(task_id):
        task = WeddingTask.query.get_or_404(task_id)

        task.task_name = request.form.get('task_name')
        task.notes = request.form.get('notes')

        # Assigned staff
        assigned_id = request.form.get('assigned_to')
        if assigned_id:
            task.assigned_to = int(assigned_id)
        else:
            task.assigned_to = None

        # Required flag
        task.required = True if request.form.get('required') else False

        # Shared flag
        task.shared = True if request.form.get('shared') else False

        # Order
        new_order = request.form.get('order')
        if new_order:
            task.order = int(new_order)

        db.session.commit()

        return redirect(url_for('wedding_details_hub', wedding_id=task.wedding_id))

    @app.route('/admin/wedding_task/<int:task_id>/toggle')
    def wedding_task_toggle(task_id):
        task = WeddingTask.query.get_or_404(task_id)

        # Flip completion state
        task.completed = not task.completed

        # If completed, set done_by + done_at
        if task.completed:
            task.done_by = current_user.id
            task.done_at = datetime.utcnow()
        else:
            task.done_by = None
            task.done_at = None

        db.session.commit()

        return redirect(url_for('wedding_details_hub', wedding_id=task.wedding_id))


    @app.route('/admin/wedding_template/add', methods=['POST'])
    def wedding_template_add():
        name = request.form.get('field_name')
        field_type = request.form.get('field_type')
        category = request.form.get('category')
        required = bool(request.form.get('required'))
        staff_visible = bool(request.form.get('staff_visible'))
        coordinator_visible = bool(request.form.get('coordinator_visible'))
        default_value = request.form.get('default_value')

        max_order = db.session.query(
            db.func.max(WeddingTemplateField.field_order)
        ).scalar() or 0

        new_field = WeddingTemplateField(
            field_name=name,
            field_type=field_type,
            category=category,
            required=required,
            staff_visible=staff_visible,
            coordinator_visible=coordinator_visible,
            default_value=default_value,
            field_order=max_order + 1,
            active=True
        )

        db.session.add(new_field)
        db.session.commit()

        return redirect(url_for('wedding_template'))


    @app.route('/admin/wedding_template/toggle/<int:field_id>')
    def wedding_template_toggle(field_id):
        field = WeddingTemplateField.query.get_or_404(field_id)
        field.active = not field.active
        db.session.commit()
        return redirect(url_for('wedding_template'))

    @app.route('/admin/wedding_template/move/<int:field_id>/<string:direction>')
    def wedding_template_move(field_id, direction):
        field = WeddingTemplateField.query.get_or_404(field_id)

        if direction == 'up':
            field.field_order -= 1
        elif direction == 'down':
            field.field_order += 1

        if field.field_order < 0:
            field.field_order = 0

        db.session.commit()
        return redirect(url_for('wedding_template'))

    @app.route('/admin/wedding_template/edit/<int:field_id>', methods=['POST'])
    def wedding_template_edit(field_id):
        field = WeddingTemplateField.query.get_or_404(field_id)

        field.field_name = request.form.get('field_name')
        field.field_type = request.form.get('field_type')
        field.category = request.form.get('category')
        field.required = bool(request.form.get('required'))
        field.staff_visible = bool(request.form.get('staff_visible'))
        field.coordinator_visible = bool(request.form.get('coordinator_visible'))
        field.default_value = request.form.get('default_value')

        db.session.commit()
        return redirect(url_for('wedding_template'))



    @app.route('/wedding/<int:wedding_id>/tasks')
    @login_required
    def wedding_tasks(wedding_id):

        # Staff only see staff tasks
        if current_user.role == 'staff':
            tasks = WeddingTask.query.filter_by(
                wedding_id=wedding_id,
                task_type='staff'
            ).order_by(WeddingTask.id).all()

        # Coordinators + managers see everything
        else:
            tasks = WeddingTask.query.filter_by(
                wedding_id=wedding_id
            ).order_by(WeddingTask.id).all()

        return render_template(
            'wedding_tasks.html',
            tasks=tasks,
            user=current_user
        )

    @app.route('/update_task', methods=['POST'])
    @login_required
    def update_task():
        task_id = request.form['task_id']
        is_done = request.form['is_done'] == 'true'

        task = WeddingTask.query.get(task_id)

        if is_done:
            task.is_done = True
            task.done_by = current_user.id
            task.done_by_name = current_user.full_name
            task.done_at = datetime.utcnow()
        else:
            task.is_done = False
            task.done_by = None
            task.done_by_name = None
            task.done_at = None

        db.session.commit()
        return "OK"

    @app.route('/wedding/<int:wedding_id>/task_admin')
    @login_required
    def wedding_task_admin(wedding_id):

        # Allow admin, manager, coordinator
        if current_user.role not in ['admin', 'manager', 'coordinator']:
            return "Access denied", 403

        tasks = WeddingTask.query.filter_by(wedding_id=wedding_id).order_by(WeddingTask.id).all()

        return render_template(
            'wedding_task_admin.html',
            tasks=tasks,
            wedding_id=wedding_id
        )

    @app.route('/add_task', methods=['POST'])
    @login_required
    def add_task():
        wedding_id = request.form['wedding_id']
        task_name = request.form['task_name']
        task_type = request.form['task_type']

        # Create new task
        new_task = WeddingTask(
            wedding_id = wedding_id,
            task_name = task_name,
            task_type = task_type,
            is_done = False
        )

        db.session.add(new_task)
        db.session.commit()

        return redirect(f'/wedding/{wedding_id}/task_admin')

    @app.route('/admin/wedding/<int:wedding_id>/staff/add', methods=['POST'])
    def wedding_staff_add(wedding_id):
        employee_id = request.form.get('employee_id')
        role = request.form.get('role')

        new_staff = WeddingStaff(
            wedding_id=wedding_id,
            employee_id=employee_id,
            role=role
        )

        db.session.add(new_staff)
        db.session.commit()

        return redirect(url_for('wedding_details_hub', wedding_id=wedding_id))


    @app.route('/admin/wedding_task/<int:task_id>/delete')
    def wedding_task_delete(task_id):
        task = WeddingTask.query.get_or_404(task_id)
        wedding_id = task.wedding_id

        db.session.delete(task)
        db.session.commit()

        return redirect(url_for('wedding_details_hub', wedding_id=wedding_id))

    @app.route('/edit_task', methods=['POST'])
    @login_required
    def edit_task():
        task_id = request.form['task_id']
        wedding_id = request.form['wedding_id']
        task_name = request.form['task_name']
        task_type = request.form['task_type']

        task = WeddingTask.query.get(task_id)

        if task:
            task.task_name = task_name
            task.task_type = task_type
            db.session.commit()

        return redirect(f'/wedding/{wedding_id}/task_admin')

    @app.route('/admin/wedding_staff/<int:staff_id>/remove')
    def wedding_staff_remove(staff_id):
        staff = WeddingStaff.query.get_or_404(staff_id)
        wedding_id = staff.wedding_id

        db.session.delete(staff)
        db.session.commit()

        return redirect(url_for('wedding_details_hub', wedding_id=wedding_id))

    @app.route('/admin/wedding/<int:wedding_id>/cancel', methods=['GET', 'POST'])
    def wedding_cancel(wedding_id):
        wedding = Wedding.query.get_or_404(wedding_id)

        if request.method == 'POST':
            wedding.status = 'cancelled'
            wedding.cancel_reason = request.form.get('cancel_reason')
            wedding.cancelled_at = datetime.utcnow()

            db.session.commit()

            return redirect(url_for('wedding_details_hub', wedding_id=wedding_id))

        return render_template(
            'wedding_cancel.html',
            wedding=wedding
        )


    @app.route('/admin/wedding/<int:wedding_id>/postpone', methods=['GET', 'POST'])
    def wedding_postpone(wedding_id):
        wedding = Wedding.query.get_or_404(wedding_id)

        if request.method == 'POST':
            new_date = request.form.get('new_date')

            # Update wedding status + date
            wedding.status = 'postponed'
            wedding.postpone_reason = request.form.get('postpone_reason')
            wedding.postponed_at = datetime.utcnow()

            # Save new date if provided
            if new_date:
                wedding.wedding_date = datetime.strptime(new_date, '%Y-%m-%d')

            db.session.commit()

            return redirect(url_for('wedding_details_hub', wedding_id=wedding_id))

        return render_template(
            'wedding_postpone.html',
            wedding=wedding
        )

    @app.route('/admin/wedding/<int:wedding_id>/archive', methods=['GET', 'POST'])
    def wedding_archive(wedding_id):
        wedding = Wedding.query.get_or_404(wedding_id)

        if request.method == 'POST':
            wedding.status = 'archived'
            wedding.archived_at = datetime.utcnow()
            wedding.archive_reason = request.form.get('archive_reason')

            db.session.commit()

            return redirect(url_for('wedding_details_hub', wedding_id=wedding_id))

        return render_template(
            'wedding_archive.html',
            wedding=wedding
        )

    @app.route('/admin/wedding/<int:wedding_id>/restore')
    def wedding_restore(wedding_id):
        wedding = Wedding.query.get_or_404(wedding_id)

        # Restore wedding to active state
        wedding.status = 'active'

        # Clear status metadata
        wedding.cancel_reason = None
        wedding.cancelled_at = None
        wedding.postpone_reason = None
        wedding.postponed_at = None
        wedding.archive_reason = None
        wedding.archived_at = None

        db.session.commit()

        return redirect(url_for('wedding_details_hub', wedding_id=wedding_id))

    @app.route('/admin/weddings')
    def master_wedding_list():
        weddings_active = Wedding.query.filter_by(status='active').order_by(Wedding.wedding_date.asc()).all()
        weddings_postponed = Wedding.query.filter_by(status='postponed').order_by(Wedding.wedding_date.asc()).all()
        weddings_cancelled = Wedding.query.filter_by(status='cancelled').order_by(Wedding.wedding_date.asc()).all()
        weddings_archived = Wedding.query.filter_by(status='archived').order_by(Wedding.wedding_date.asc()).all()

        return render_template(
            'master_wedding_list.html',
            weddings_active=weddings_active,
            weddings_postponed=weddings_postponed,
            weddings_cancelled=weddings_cancelled,
            weddings_archived=weddings_archived
        )


    @app.route('/admin/wedding/add', methods=['GET', 'POST'])
    def wedding_add():
        if request.method == 'POST':
            bride_name = request.form.get('bride_name')
            groom_name = request.form.get('groom_name')
            wedding_date = request.form.get('wedding_date')

            new_wedding = Wedding(
                bride_name=bride_name,
                groom_name=groom_name,
                wedding_date=datetime.strptime(wedding_date, '%Y-%m-%d'),
                status='active'
            )

            db.session.add(new_wedding)
            db.session.commit()

            # -----------------------------------------
            # BASIC AUTO-POPULATE WEDDING DETAILS
            # -----------------------------------------

            basic_fields = [
                # Ceremony
                ('ceremony', 'Ceremony Location', 'text', ''),
                ('ceremony', 'Celebrant', 'text', ''),
                ('ceremony', 'Ceremony Start Time', 'text', ''),

                # Reception
                ('reception', 'Reception Location', 'text', ''),
                ('reception', 'Reception Start Time', 'text', ''),
                ('reception', 'Guest Count', 'number', ''),

                # Menu
                ('menu', 'Entrée', 'textarea', ''),
                ('menu', 'Main', 'textarea', ''),
                ('menu', 'Dessert', 'textarea', ''),

                # Setup
                ('setup', 'Table Layout', 'textarea', ''),
                ('setup', 'Decor Notes', 'textarea', ''),
                ('setup', 'Audio/Visual Requirements', 'textarea', ''),

                # Timeline
                ('timeline', 'Arrival Time', 'text', ''),
                ('timeline', 'Speeches Time', 'text', ''),
                ('timeline', 'Cake Cutting Time', 'text', ''),
            ]

            for category, field_name, field_type, default_value in basic_fields:
                detail = WeddingDetail(
                    wedding_id=new_wedding.id,
                    category=category,
                    field_name=field_name,
                    field_type=field_type,
                    value=default_value,
                    coordinator_visible=True,
                    staff_visible=True
                )
                db.session.add(detail)

            db.session.commit()

            return redirect(url_for('wedding_details_hub', wedding_id=new_wedding.id))

        return render_template('wedding_add.html')

    @app.route('/admin/task_library')
    def task_library():
        tasks = WeddingTaskLibrary.query.order_by(WeddingTaskLibrary.default_order.asc()).all()
        return render_template('task_library.html', tasks=tasks)

    @app.route('/admin/task_library/toggle/<int:task_id>')
    def task_library_toggle(task_id):
        task = WeddingTaskLibrary.query.get_or_404(task_id)
        task.active = not task.active
        db.session.commit()
        return redirect(url_for('task_library'))



    @app.route('/admin/task_library/<int:task_id>/activate')
    def task_library_activate(task_id):
        task = WeddingTaskLibrary.query.get_or_404(task_id)
        task.active = True
        db.session.commit()
        return redirect(url_for('task_library'))

    @app.route('/admin/task_library/<int:task_id>/deactivate')
    def task_library_deactivate(task_id):
        task = WeddingTaskLibrary.query.get_or_404(task_id)
        task.active = False
        db.session.commit()
        return redirect(url_for('task_library'))

    @app.route('/admin/task_library/<int:task_id>/delete')
    def task_library_delete(task_id):
        task = WeddingTaskLibrary.query.get_or_404(task_id)
        db.session.delete(task)
        db.session.commit()
        return redirect(url_for('task_library'))

    @app.route('/admin/task_library/add', methods=['GET', 'POST'])
    def task_library_add():
        if request.method == 'POST':
            task_name = request.form.get('task_name')
            task_type = request.form.get('task_type')
            default_category = request.form.get('default_category')
            default_order = int(request.form.get('default_order') or 0)
            default_required = bool(request.form.get('default_required'))
            default_shared = bool(request.form.get('default_shared'))
            default_notes = request.form.get('default_notes')

            new_task = WeddingTaskLibrary(
                task_name=task_name,
                task_type=task_type,
                default_category=default_category,
                default_order=default_order,
                default_required=default_required,
                default_shared=default_shared,
                default_notes=default_notes,
                active=True
            )

            db.session.add(new_task)
            db.session.commit()

            return redirect(url_for('task_library'))

        return render_template('task_library_add.html')



    @app.route('/admin/details_library/<int:detail_id>/activate')
    def details_library_activate(detail_id):
        detail = WeddingDetailLibrary.query.get_or_404(detail_id)
        detail.active = True
        db.session.commit()
        return redirect(url_for('details_library'))

    @app.route('/admin/details_library/<int:detail_id>/deactivate')
    def details_library_deactivate(detail_id):
        detail = WeddingDetailLibrary.query.get_or_404(detail_id)
        detail.active = False
        db.session.commit()
        return redirect(url_for('details_library'))

    @app.route('/admin/details_library/add', methods=['GET', 'POST'])
    def details_library_add():
        if request.method == 'POST':
            category = request.form.get('category')
            field_name = request.form.get('field_name')
            field_type = request.form.get('field_type')
            default_value = request.form.get('default_value')
            coordinator_visible = bool(request.form.get('coordinator_visible'))
            staff_visible = bool(request.form.get('staff_visible'))
            default_order = int(request.form.get('default_order') or 0)
            default_notes = request.form.get('default_notes')

            new_detail = WeddingDetailLibrary(
                category=category,
                field_name=field_name,
                field_type=field_type,
                default_value=default_value,
                coordinator_visible=coordinator_visible,
                staff_visible=staff_visible,
                default_order=default_order,
                default_notes=default_notes,
                active=True
            )

            db.session.add(new_detail)
            db.session.commit()

            return redirect(url_for('details_library'))

        return render_template('details_library_add.html')

    @app.route('/admin/details_library/<int:detail_id>/edit', methods=['GET', 'POST'])
    def details_library_edit(detail_id):
        detail = WeddingDetailLibrary.query.get_or_404(detail_id)

        if request.method == 'POST':
            detail.category = request.form.get('category')
            detail.field_name = request.form.get('field_name')
            detail.field_type = request.form.get('field_type')
            detail.default_value = request.form.get('default_value')
            detail.coordinator_visible = bool(request.form.get('coordinator_visible'))
            detail.staff_visible = bool(request.form.get('staff_visible'))
            detail.default_order = int(request.form.get('default_order') or 0)
            detail.default_notes = request.form.get('default_notes')

            db.session.commit()
            return redirect(url_for('details_library'))

        return render_template('details_library_edit.html', detail=detail)


    @app.route('/admin/details_library/<int:detail_id>/delete')
    def details_library_delete(detail_id):
        detail = WeddingDetailLibrary.query.get_or_404(detail_id)
        db.session.delete(detail)
        db.session.commit()
        return redirect(url_for('details_library'))


    @app.route('/weddings_menu')
    @login_required
    def weddings_menu():
        weddings = Wedding.query.order_by(Wedding.date.asc()).all()
        return render_template('weddings_menu.html', weddings=weddings, user=current_user)



    @app.route('/admin/task_library/move/<int:task_id>/<string:direction>')
    def task_library_move(task_id, direction):
        task = WeddingTaskLibrary.query.get_or_404(task_id)

        if direction == 'up':
            task.default_order -= 1
        elif direction == 'down':
            task.default_order += 1

        if task.default_order < 0:
            task.default_order = 0

        db.session.commit()
        return redirect(url_for('task_library'))

    @app.route('/client_view')
    def client_view():
        client_id = request.args.get('client', type=int) or request.args.get('client_filter', type=int)
        start_date = request.args.get('start_date')
        end_date = request.args.get('end_date')
        page = int(request.args.get('page', 1))
        per_page = 50

        lessons = []
        total = 0
        client_obj = None

        # ---------------------------------------------------------
        # LOAD ALL CLIENTS
        # ---------------------------------------------------------
        clients = db.session.query(Client).order_by(Client.full_name.asc()).all()
        client_names = [(c.client_id, c.full_name) for c in clients]

        # ---------------------------------------------------------
        # LOAD ALL HORSES
        # ---------------------------------------------------------
        horses = db.session.query(Horse).order_by(Horse.horse.asc()).all()

        # ---------------------------------------------------------
        # LOAD ALL TIMES  <-- REQUIRED FOR CHANGE TIME TOOL
        # ---------------------------------------------------------
        times = db.session.query(Time).order_by(Time.timerange.asc()).all()


        # ---------------------------------------------------------
        # LOOK UP SELECTED CLIENT
        # ---------------------------------------------------------
        if client_id:
            client_obj = Client.query.get(client_id)

            if client_obj:
                query = db.session.query(Lesson).filter(
                    Lesson.client == client_obj.full_name
                )

                if start_date:
                    query = query.filter(Lesson.lesson_date >= start_date)
                if end_date:
                    query = query.filter(Lesson.lesson_date <= end_date)

                total = query.count()

                lessons = (
                    query.order_by(
                        db.func.date(Lesson.lesson_date).desc(),
                        Lesson.lesson_id.desc()
                    )
                    .offset((page - 1) * per_page)
                    .limit(per_page)
                    .all()
                )

        return render_template(
            'client_view.html',
            lessons=lessons,
            client_filter=client_id,
            start_date=start_date,
            end_date=end_date,
            page=page,
            total=total,
            per_page=per_page,
            client_names=client_names,
            client_obj=client_obj,
            horses=horses,
            times=times,                     # <-- NOW INCLUDED
            today=date.today().isoformat()
        )

    return app


app = create_app()


if __name__ == '__main__':
    app = create_app()
    app.run(host='0.0.0.0', port=5000, debug=True)