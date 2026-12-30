from extensions import db
from datetime import datetime
from flask_login import UserMixin


class Account(db.Model, UserMixin):
    __tablename__ = "accounts"

    id = db.Column(db.Integer, primary_key=True)
    full_name = db.Column(db.String(120), nullable=False)
    phone = db.Column(db.String(30))
    active = db.Column(db.Boolean, default=True)

    username = db.Column(db.String(120), unique=True)
    password_hash = db.Column(db.String(200))

    role = db.Column(db.String(50), nullable=False)

    setup_code = db.Column(db.String(20), unique=True)
    pin_hash = db.Column(db.String(200))
    pin_failures = db.Column(db.Integer, default=0)
    locked_until = db.Column(db.DateTime)

    # ⭐ REQUIRED BY FLASK-LOGIN ⭐
    @property
    def is_active(self):
        return self.active

    @property
    def is_authenticated(self):
        return True

    @property
    def is_anonymous(self):
        return False

    def get_id(self):
        return str(self.id)

class FixedExpenses(db.Model):
    __tablename__ = "fixed_expenses"

    id = db.Column(db.Integer, primary_key=True)

    cold_room = db.Column(db.Float)
    cold_room_gst = db.Column(db.Boolean)

    water = db.Column(db.Float)
    water_gst = db.Column(db.Boolean)

    electricity = db.Column(db.Float)
    electricity_gst = db.Column(db.Boolean)

    gas = db.Column(db.Float)
    gas_gst = db.Column(db.Boolean)

    waste = db.Column(db.Float)
    waste_gst = db.Column(db.Boolean)

    advertising = db.Column(db.Float)
    advertising_gst = db.Column(db.Boolean)

    marq_maint = db.Column(db.Float)
    marq_maint_gst = db.Column(db.Boolean)

    essentials = db.Column(db.Float)
    essentials_gst = db.Column(db.Boolean)

    insurance = db.Column(db.Float)
    insurance_gst = db.Column(db.Boolean)

    rates = db.Column(db.Float)
    rates_gst = db.Column(db.Boolean)

    admin = db.Column(db.Float)
    admin_gst = db.Column(db.Boolean)

    clean_setup = db.Column(db.Float)
    clean_setup_gst = db.Column(db.Boolean)

    morning_setup = db.Column(db.Float)
    morning_setup_gst = db.Column(db.Boolean)

    mowing = db.Column(db.Float)
    mowing_gst = db.Column(db.Boolean)

    kitchen_hand = db.Column(db.Float)
    kitchen_hand_gst = db.Column(db.Boolean)

    # ⭐ NEW FIXED EXPENSES
    max = db.Column(db.Numeric(10,2))
    max_gst = db.Column(db.Boolean)

    stephen = db.Column(db.Numeric(10,2))
    stephen_gst = db.Column(db.Boolean)

    bar_staff = db.Column(db.Numeric(10,2))
    bar_staff_gst = db.Column(db.Boolean)

    wedding_coordinator = db.Column(db.Numeric(10,2))
    wedding_coordinator_gst = db.Column(db.Boolean)

class VendorProfile(db.Model):
    __tablename__ = "vendor_profiles"

    id = db.Column(db.Integer, primary_key=True)

    name = db.Column(db.String(200), nullable=False)

    # Optional but very valuable later
    abn = db.Column(db.String(20))

    # Recognition keywords
    keyword1 = db.Column(db.String(100))
    keyword2 = db.Column(db.String(100))
    keyword3 = db.Column(db.String(100))

    active = db.Column(db.Boolean, default=True)

    created_at = db.Column(
        db.DateTime,
        default=datetime.utcnow
    )

class FarrierSmsLog(db.Model):

    __tablename__ = "farrier_sms_log"

    sms_id = db.Column(
        db.Integer,
        primary_key=True
    )

    farrier_id = db.Column(
        db.Integer,
        db.ForeignKey('farriers.farrier_id'),
        nullable=False
    )

    mobile = db.Column(
        db.String(50)
    )

    horse_list = db.Column(
        db.Text
    )

    message_body = db.Column(
        db.Text
    )

    sent_at = db.Column(
        db.DateTime
    )

    farrier = db.relationship(
        'Farrier'
    )

class FormulaExpenses(db.Model):
    __tablename__ = "formula_expenses"

    id = db.Column(db.Integer, primary_key=True)

    drinks_per_head = db.Column(db.Float, default=6)
    decorator_per_head = db.Column(db.Float, default=14.50)

    caterer_ad_under_60 = db.Column(db.Float, default=62)
    caterer_ad_over_60 = db.Column(db.Float, default=455.50)

    caterer_ea_under_60 = db.Column(db.Float, default=72.50)
    caterer_ea_over_60 = db.Column(db.Float, default=68.25)

    caterer_raj = db.Column(db.Float, default=44)


class WaitStaffPricing(db.Model):
    __tablename__ = "wait_staff_pricing"

    id = db.Column(db.Integer, primary_key=True)
    guest_count = db.Column(db.Integer, unique=True)
    cost = db.Column(db.Float)

class WeddingPricing(db.Model):
    __tablename__ = 'wedding_pricing'

    id = db.Column(db.Integer, primary_key=True)
    wedding_type = db.Column(db.String(10))
    guest_min = db.Column(db.Integer)
    guest_max = db.Column(db.Integer)
    total_price = db.Column(db.Float)

class WeddingExpensesTemplate(db.Model):
    id = db.Column(db.Integer, primary_key=True)

    # Core
    wedding_type = db.Column(db.String(10))
    guest_count = db.Column(db.Integer)

    # GST-eligible expenses
    cold_room = db.Column(db.Float)
    cold_room_gst = db.Column(db.Boolean)

    water = db.Column(db.Float)
    water_gst = db.Column(db.Boolean)

    electricity = db.Column(db.Float)
    electricity_gst = db.Column(db.Boolean)

    gas = db.Column(db.Float)
    gas_gst = db.Column(db.Boolean)

    waste = db.Column(db.Float)
    waste_gst = db.Column(db.Boolean)

    advertising = db.Column(db.Float)
    advertising_gst = db.Column(db.Boolean)

    marq_maint = db.Column(db.Float)
    marq_maint_gst = db.Column(db.Boolean)

    essentials = db.Column(db.Float)
    essentials_gst = db.Column(db.Boolean)

    insurance = db.Column(db.Float)
    insurance_gst = db.Column(db.Boolean)

    rates = db.Column(db.Float)
    rates_gst = db.Column(db.Boolean)

    admin = db.Column(db.Float)
    admin_gst = db.Column(db.Boolean)

    clean_setup = db.Column(db.Float)
    clean_setup_gst = db.Column(db.Boolean)

    morning_setup = db.Column(db.Float)
    morning_setup_gst = db.Column(db.Boolean)

    mowing = db.Column(db.Float)
    mowing_gst = db.Column(db.Boolean)

    kitchen_hand = db.Column(db.Float)
    kitchen_hand_gst = db.Column(db.Boolean)

    decorator = db.Column(db.Float)
    decorator_gst = db.Column(db.Boolean)

    drinks = db.Column(db.Float)
    drinks_gst = db.Column(db.Boolean)

    caterer = db.Column(db.Float)
    caterer_gst = db.Column(db.Boolean)

    # STAFF — always NO GST
    wait_staff = db.Column(db.Float)
    bar_staff = db.Column(db.Float)
    coordinator = db.Column(db.Float)

    def calc_auto_fields(self):
        gc = self.guest_count or 0
        wt = (self.wedding_type or "").upper()

        # Drinks
        self.drinks = gc * 6

        # Caterer
        if wt == "AD":
            if gc <= 60:
                self.caterer = gc * 62
            else:
                self.caterer = 455.50
        elif wt == "EA":
            if gc <= 60:
                self.caterer = gc * 72.50
            else:
                self.caterer = gc * 68.25
        elif wt == "RAJ":
            self.caterer = gc * 44
        else:
            self.caterer = 0

        # Decorator
        self.decorator = gc * 14.50

        # Wait staff (lookup)
        WAIT_STAFF_TABLE = {
            40: 888.40,
            50: 888.40,
            60: 888.40,
            70: 1184.50,
            80: 1184.50,
            90: 1480.64,
            100: 1480.64,
            110: 1777.00,
            120: 2072.00,
            130: 2368.00,
            140: 2368.00,
            150: 2664.00,
            160: 2664.00,
            170: 2960.00,
            180: 2960.00,
            190: 3256.00,
            200: 3256.00,
            225: 3848.00,
            250: 4144.00,
        }
        self.wait_staff = WAIT_STAFF_TABLE.get(gc, 0)

    def _calc_gst_split(self, amount, gst_flag):
        amount = amount or 0
        if gst_flag:
            gst = amount / 11
            net = amount - gst
        else:
            gst = 0
            net = amount
        return net, gst

    def total_expenses_breakdown(self):
        self.calc_auto_fields()

        gst_fields = [
            'cold_room','water','electricity','gas','waste','advertising','marq_maint','essentials',
            'insurance','rates','admin','clean_setup','morning_setup','mowing','kitchen_hand',
            'decorator','drinks','caterer'
        ]
        staff_fields = ['wait_staff','bar_staff','coordinator']

        total_net = 0
        total_gst = 0

        for f in gst_fields:
            amount = getattr(self, f) or 0
            gst_flag = getattr(self, f + "_gst") or False
            net, gst = self._calc_gst_split(amount, gst_flag)
            total_net += net
            total_gst += gst

        for f in staff_fields:
            amount = getattr(self, f) or 0
            total_net += amount  # no GST

        return {
            "net": total_net,
            "gst": total_gst,
            "total": total_net + total_gst,
        }


class DailyEvent(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    date = db.Column(db.Date, nullable=False)
    fy = db.Column(db.String(9), nullable=False)  # "2024-2025"
    field1 = db.Column(db.String(255))
    field2 = db.Column(db.String(255))

    __table_args__ = (
        db.UniqueConstraint('date', 'fy', name='uq_daily_date_fy'),
    )

class LessonChangeLog(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    lesson_id = db.Column(db.Integer, nullable=False)
    field = db.Column(db.String(50), nullable=False)
    old_value = db.Column(db.String(255))
    new_value = db.Column(db.String(255))
    changed_at = db.Column(db.DateTime, default=datetime.utcnow)
    changed_by = db.Column(db.String(100))


class Receipt(db.Model):
    __tablename__ = "receipt"

    id = db.Column(db.Integer, primary_key=True)
    staff_id = db.Column(db.Integer, db.ForeignKey("accounts.id"))
    staff = db.relationship("Account")
    image_path = db.Column(db.String(255))
    notes = db.Column(db.Text)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    reviewed = db.Column(db.Boolean, default=False)
    category = db.Column(db.String(50))
    subfolder = db.Column(db.String(100))
    fy = db.Column(db.String(20))

    # OCR fields
    invoice_number = db.Column(db.String(50), nullable=True)
    abn = db.Column(db.String(20), nullable=True)
    total = db.Column(db.String(20), nullable=True)
    gst = db.Column(db.String(20), nullable=True)
    subtotal = db.Column(db.String(20), nullable=True)

    invoice_date = db.Column(db.Date, nullable=True)
    paid_date = db.Column(db.Date, nullable=True)
    account = db.Column(db.String(50))
    thumbnail_path = db.Column(db.String(255))
    company = db.Column(db.String(120))

class SmsLog(db.Model):
    __tablename__ = "sms_log"

    id = db.Column(db.Integer, primary_key=True)
    client_id = db.Column(db.Integer, nullable=False)
    guardian = db.Column(db.String(255))
    mobile = db.Column(db.String(50))
    message_body = db.Column(db.Text, nullable=False)
    sent_at = db.Column(db.DateTime, default=datetime.utcnow)


class Term(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    year = db.Column(db.Integer, nullable=False)
    term_number = db.Column(db.Integer, nullable=False)  # 1–4
    start_date = db.Column(db.Date, nullable=False)
    end_date = db.Column(db.Date, nullable=False)
    week_pattern = db.Column(db.String(20), default="Sun-Sat")  # or "Mon-Sun"
    weeks = db.Column(db.Integer, default=10)
    active = db.Column(db.Boolean, default=False)
    start_day = db.Column(db.String(20))
    end_day = db.Column(db.String(20))

    @property
    def label(self):
        return f"Term {self.term_number} {self.year}"



class GroupPricing(db.Model):
    __tablename__ = "group_pricing"

    id = db.Column(db.Integer, primary_key=True)
    group_priv = db.Column(db.String(10), unique=True, nullable=False)

    weekly_price = db.Column(db.Float, default=0)
    fortnightly_price = db.Column(db.Float, default=0)
    full_price = db.Column(db.Float, default=0)

    two_course_weekly = db.Column(db.Float, default=0)
    two_course_fortnightly = db.Column(db.Float, default=0)
    two_course_full = db.Column(db.Float, default=0)

    sibling_weekly = db.Column(db.Float, default=0)
    sibling_fortnightly = db.Column(db.Float, default=0)
    sibling_full = db.Column(db.Float, default=0)




class CourseFormSubmission(db.Model):
    id = db.Column(db.Integer, primary_key=True)

    client_id = db.Column(db.Integer, db.ForeignKey('clients.client_id'))
    client = db.relationship('Client')

    # JotForm submission ID (dedupe key)
    jotform_id = db.Column(db.String(50), unique=True)

    # Rider details
    rider_name = db.Column(db.String(120))

    # LEGACY FIELD — keep for UI compatibility
    courseno = db.Column(db.String(50))

    # FT / W
    ftor = db.Column(db.String(50))

    # Horse preferences
    horse_1 = db.Column(db.String(120))
    horse_2 = db.Column(db.String(120))
    horse_3 = db.Column(db.String(120))

    # Notes
    notes = db.Column(db.String(500))
    cherbon_notes = db.Column(db.String(255))

    # Term info
    term_year = db.Column(db.Integer)
    term_number = db.Column(db.Integer)

    # Submission timestamp
    submitted_at = db.Column(db.DateTime)

    # Processing status
    status = db.Column(db.String(20), default="unprocessed")

    original_course = db.Column(db.String(50))   # What parent submitted
    current_course  = db.Column(db.String(50))   # What teacher allocated
    teacher_changed = db.Column(db.Boolean, default=False)
    ignore_jotform = db.Column(db.Boolean, default=False)
    frequency = db.Column(db.String(1), default='W')      # 'W' = weekly, 'F' = fortnightly
    start_week = db.Column(db.String(2), nullable=True)   # None, 'W1', 'W2'
    price = db.Column(db.Integer, nullable=True)          # price in cents or dollars (your c
    cancelled = db.Column(db.Boolean, default=False)

    price = db.Column(db.Numeric(10, 2))
    price_override = db.Column(db.Numeric(10, 2), nullable=True)
    price_locked = db.Column(db.Boolean, default=False)

    # Term lifecycle status
    term_status = db.Column(db.String(1), default='A')
    # 'A' = active, 'B' = back next term, 'C' = cancelled

    # If status = 'B', store when they return
    return_year = db.Column(db.Integer, nullable=True)
    return_term = db.Column(db.Integer, nullable=True)

    # Notes for B or C riders
    status_notes = db.Column(db.String(255), nullable=True)




class CourseEnrolment(db.Model):
    id = db.Column(db.Integer, primary_key=True)

    rider_name = db.Column(db.String(120))
    course_code = db.Column(db.String(50))

    term_year = db.Column(db.Integer)
    term_number = db.Column(db.Integer)

    created_at = db.Column(db.DateTime)



class Employee(db.Model):
    __tablename__ = "employees"

    id = db.Column(db.Integer, primary_key=True)
    full_name = db.Column(db.String(120), nullable=False)
    setup_code = db.Column(db.String(20), unique=True)
    phone = db.Column(db.String(30))  # <-- NEW FIELD
    pin_hash = db.Column(db.String(200))
    active = db.Column(db.Boolean, default=True)

    # Lockout system
    pin_failures = db.Column(db.Integer, default=0)
    locked_until = db.Column(db.DateTime, nullable=True)
    role = db.Column(db.String(50), default='staff')

class EmployeeHours(db.Model):
    id = db.Column(db.Integer, primary_key=True)

    # UPDATED: link to Account instead of Employee
    account_id = db.Column(db.Integer, db.ForeignKey("accounts.id"))

    date = db.Column(db.Date)
    sign_in = db.Column(db.DateTime)
    break_start = db.Column(db.DateTime)
    break_end = db.Column(db.DateTime)
    sign_out = db.Column(db.DateTime)

    auto_prompted = db.Column(db.Boolean, default=False)

    # UPDATED: relationship to Account
    account = db.relationship("Account", backref="hours")

    submitted_at = db.Column(db.DateTime)

    corrected = db.Column(db.Boolean, default=False)
    corrected_at = db.Column(db.DateTime)
    corrected_by = db.Column(db.Integer)  # admin user ID


class GiftVoucherSubmission(db.Model):
    id = db.Column(db.Integer, primary_key=True)

    submission_id = db.Column(db.String(64), unique=True, nullable=False)
    created_at = db.Column(db.DateTime, nullable=False)

    purchaser_name = db.Column(db.String(120))
    purchaser_email = db.Column(db.String(120))
    purchaser_mobile = db.Column(db.String(40))

    recipient_name = db.Column(db.String(120))
    ridden_before = db.Column(db.String(20))

    voucher_choice = db.Column(db.String(120))
    quantity = db.Column(db.String(10))
    ride_type = db.Column(db.String(200))
    credit_amount = db.Column(db.String(20))

    voucher_number = db.Column(db.String(32))
    amount_payable = db.Column(db.String(20))

    message_to_recipient = db.Column(db.Text)

    ignored = db.Column(db.Boolean, default=False)
    processed = db.Column(db.Boolean, default=False)
    processed_at = db.Column(db.DateTime)



class Client(db.Model):
    __tablename__ = 'clients'

    # --- Identity ---
    client_id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    full_name = db.Column(db.String)

    # --- Guardian / Family ---
    guardian_name = db.Column(db.String)
    guardian_contact = db.Column(db.String)   # legacy field, safe to keep
    guardian2_name = db.Column(db.String)
    mobile2 = db.Column(db.String)
    email_guardian2 = db.Column(db.String)

    # --- Contact ---
    mobile = db.Column(db.String)
    email_primary = db.Column(db.String)
    email_secondary = db.Column(db.String)

    # --- Rider Details ---
    age = db.Column(db.Integer)
    weight_kg = db.Column(db.Integer, nullable=True)
    height_cm = db.Column(db.Integer, nullable=True)

    # --- Admin / Compliance ---
    disclaimer = db.Column(db.Integer)
    disclaimer_date = db.Column(db.Date, nullable=True)
    disclaimer_source = db.Column(db.String, nullable=True)
    disclaimer_version = db.Column(db.String, nullable=True)
    invoice_required = db.Column(db.Boolean, default=False)
    jotform_submission_id = db.Column(db.String)

    # --- NDIS ---
    ndis_number = db.Column(db.String)
    ndis_code = db.Column(db.String)

    # --- Notes ---
    notes = db.Column(db.String)
    notes2 = db.Column(db.String)

class JotformFetchState(db.Model):
    __tablename__ = 'jotform_fetch_state'

    id = db.Column(db.Integer, primary_key=True)
    last_fetched_submission_id = db.Column(db.String, default="0")
    last_fetched_timestamp = db.Column(db.DateTime)



class UpgradeItem(db.Model):
    __tablename__ = 'upgrade_items'

    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(255), nullable=False)
    notes = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)






class LessonInvite(db.Model):
    __tablename__ = 'lesson_invites'

    id = db.Column(db.Integer, primary_key=True)
    lesson_id = db.Column(db.Integer, nullable=True)
    token = db.Column(db.String, nullable=False)
    mobile = db.Column(db.String, nullable=False)
    riders_requested = db.Column(db.Integer, nullable=False)
    cost_per_person = db.Column(db.Float, nullable=False)
    time_frame = db.Column(db.String, nullable=True)
    lesson_type = db.Column(db.String, nullable=True)
    group_priv = db.Column(db.String(20))   # 🔥 ADD THIS LINE
    status = db.Column(db.String, nullable=False)
    lesson_date = db.Column(db.Date, nullable=False)

class WeeklyEvent(db.Model):
    __tablename__ = "weekly_events"

    id = db.Column(db.Integer, primary_key=True)
    week_start = db.Column(db.Date, nullable=False)
    fy = db.Column(db.String, nullable=False)

class TrailRideSubmission(db.Model):
    __tablename__ = 'trail_ride_submissions'

    id = db.Column(db.Integer, primary_key=True)
    submission_id = db.Column(db.String(255), unique=True, nullable=False)
    form_id = db.Column(db.String(255), nullable=False)
    raw_payload = db.Column(db.JSON, nullable=False)
    received_at = db.Column(db.DateTime, nullable=False, default=datetime.utcnow)
    processed = db.Column(db.Boolean, nullable=False, default=False)
    ignored = db.Column(db.Boolean, nullable=False, default=False)
    needs_client_match = db.Column(db.Boolean, nullable=False, default=False)
    jotform_id = db.Column(db.String(255))



class TeacherBlock(db.Model):
    __tablename__ = "teacher_blocks"

    id = db.Column(db.Integer, primary_key=True)
    date = db.Column(db.String, nullable=False)
    block_key = db.Column(db.String, nullable=False)

    horse = db.Column(db.String, nullable=True)
    teacher_name = db.Column(db.String, nullable=True)
    notes = db.Column(db.String, nullable=True)

    # Optional: timestamp for debugging
    created_at = db.Column(db.DateTime, default=datetime.utcnow)


class LessonTeacherTag(db.Model):
    __tablename__ = "lesson_teacher_tags"

    id = db.Column(db.Integer, primary_key=True)
    lesson_id = db.Column(db.Integer, unique=True, nullable=False)
    lesson_date = db.Column(db.Date, nullable=False)

    t1 = db.Column(db.Boolean, default=False)
    t2 = db.Column(db.Boolean, default=False)
    t3 = db.Column(db.Boolean, default=False)
    t4 = db.Column(db.Boolean, default=False)
    t5 = db.Column(db.Boolean, default=False)

    updated_at = db.Column(db.DateTime, server_default=db.func.now(), onupdate=db.func.now())


class CourseReference(db.Model):
    id = db.Column(db.Integer, primary_key=True)

    course_code = db.Column(db.String(10), unique=True, nullable=False)
    display_label = db.Column(db.String(120), nullable=False)

    day_of_week = db.Column(db.String(10), nullable=False)

    # NEW — replaces start_time + end_time
    timerange = db.Column(db.String(20), nullable=False)

    lesson_type = db.Column(db.String(20), nullable=False)
    group_priv = db.Column(db.String(5), nullable=False)

    sort_order = db.Column(db.Integer, default=0)
    active = db.Column(db.Boolean, default=True)



class DisclaimerState(db.Model):
    __tablename__ = 'disclaimer_state'

    id = db.Column(db.Integer, primary_key=True)
    max_disclaimer_number = db.Column(db.Integer, nullable=False, default=0)


class IncomingSubmission(db.Model):
    __tablename__ = 'incoming_submissions'

    id = db.Column(db.Integer, primary_key=True)

    # PRIMARY DEDUPE KEY (must always be set)
    submission_id = db.Column(db.String, index=True, nullable=False)

    # JotForm form ID
    form_id = db.Column(db.String, nullable=False)

    # Raw JSON payload
    raw_payload = db.Column(db.JSON, nullable=False)

    # REAL JotForm timestamp (created_at)
    received_at = db.Column(db.DateTime, index=True, nullable=False)

    # Processing flags
    processed = db.Column(db.Boolean, default=False)
    processed_at = db.Column(db.DateTime)

    # Secondary dedupe
    unique_hash = db.Column(db.String(64), index=True)

    # Invite flow
    needs_client_match = db.Column(db.Boolean, default=False)

    # Disclaimer flow
    ignored = db.Column(db.Boolean, default=False)

    # JotForm ID (same as submission_id)
    jotform_id = db.Column(db.String, index=True)

    # ⭐ NEW FIELD
    universal_disclaimer = db.Column(db.Integer)
    display_names = db.Column(db.String(255))

    # ⭐ NEW FIELDS FOR CONFLICT RESOLUTION STATE
    resolved_riders = db.Column(db.JSON, default=dict)        # { "1": true, "2": false }
    cleared_matches = db.Column(db.JSON, default=dict)        # { "1": true }

class GeneralEnquirySubmission(db.Model):
    __tablename__ = "general_enquiry_submissions"

    id = db.Column(db.Integer, primary_key=True)
    submission_id = db.Column(db.String(64), unique=True, nullable=False)

    created_at = db.Column(db.DateTime, nullable=False)

    rider_name = db.Column(db.String(120))
    rider_age = db.Column(db.Integer)
    rider_height_cm = db.Column(db.Integer)
    rider_weight_kg = db.Column(db.Integer)

    email_address = db.Column(db.String(120))
    mobile_phone = db.Column(db.String(40))
    processed = db.Column(db.Boolean, default=False)
    processed_at = db.Column(db.DateTime)
    comments = db.Column(db.Text)
    ignored = db.Column(db.Boolean, default=False)

    def __repr__(self):
        return f"<GeneralEnquirySubmission {self.submission_id}>"



class TeacherTime(db.Model):
    __tablename__ = 'teacher_time'
    id = db.Column(db.Integer, primary_key=True)
    teacher_key = db.Column(db.String(64), nullable=False, index=True)  # e.g. "Teacher 1"
    weekday = db.Column(db.Integer, nullable=False, index=True)         # 0=Mon … 6=Sun
    time = db.Column(db.String(16), nullable=False)                     # "08:00"


class ShoeingType(db.Model):
    __tablename__ = "shoeing_types"

    shoeing_type_id = db.Column(
        db.Integer,
        primary_key=True
    )

    description = db.Column(
        db.String(100),
        nullable=False,
        unique=True
    )

    active = db.Column(
        db.Boolean,
        default=True
    )

    horses = db.relationship(
        "Horse",
        backref="shoeing_type",
        lazy=True
    )

class Horse(db.Model):
    __tablename__ = 'horses'

    horse_id = db.Column(db.Integer, primary_key=True)

    horse = db.Column(db.Text)
    orderpdk = db.Column(db.Integer)

    age = db.Column(db.Integer)
    sex = db.Column(db.String(20))

    farrier_id = db.Column(
        db.Integer,
        db.ForeignKey('farriers.farrier_id')
    )

    shoeing_type_id = db.Column(
        db.Integer,
        db.ForeignKey('shoeing_types.shoeing_type_id')
    )

    farrier_interval_days = db.Column(
        db.Integer,
        default=42
    )

    last_farrier_visit = db.Column(
        db.Date
    )

class Farrier(db.Model):
    __tablename__ = 'farriers'

    farrier_id = db.Column(db.Integer, primary_key=True)

    name = db.Column(db.String(100))
    mobile = db.Column(db.String(50))

    active = db.Column(db.Boolean, default=True)

    horses = db.relationship(
        "Horse",
        backref="farrier",
        lazy=True
    )

class FarrierService(db.Model):
    __tablename__ = 'farrier_services'

    service_id = db.Column(db.Integer, primary_key=True)

    horse_id = db.Column(
        db.Integer,
        db.ForeignKey('horses.horse_id'),
        nullable=False
    )

    farrier_id = db.Column(
        db.Integer,
        db.ForeignKey('farriers.farrier_id')
    )

    service_date = db.Column(db.Date, nullable=False)

    shoeing_type = db.Column(db.String(100))

    invoice_number = db.Column(db.String(50))
    notes = db.Column(db.Text)

class Teacher(db.Model):
    __tablename__ = 'teachers'
    teacher_id = db.Column(db.Integer, primary_key=True)
    teacher = db.Column(db.String(100), nullable=False, unique=True)


class Time(db.Model):
    __tablename__ = 'times'
    time_id = db.Column(db.Integer, primary_key=True)
    timerange = db.Column(db.Text, unique=True)   # ✅ enforce one row per timerange
    length = db.Column(db.Text)

class LessonTimeMaster(db.Model):
    __tablename__ = 'lesson_time_master'

    id = db.Column(db.Integer, primary_key=True)

    time_id = db.Column(
        db.Integer,
        db.ForeignKey('times.time_id'),
        nullable=False
    )

    weekday = db.Column(
        db.Integer,
        nullable=False
    )

    __table_args__ = (
        db.UniqueConstraint(
            'time_id',
            'weekday',
            name='uq_lesson_time_weekday'
        ),
    )

class BlockoutDate(db.Model):
    __tablename__ = 'blockout_dates'
    id = db.Column(db.Integer, primary_key=True)
    block_date = db.Column(db.Date, nullable=False)
    reason = db.Column(db.String(255))

class BlockoutRange(db.Model):
    __tablename__ = 'blockout_ranges'
    id = db.Column(db.Integer, primary_key=True)
    start_date = db.Column(db.Date, nullable=False)
    end_date = db.Column(db.Date, nullable=False)
    reason = db.Column(db.String(255))

class Lesson(db.Model):
    __tablename__ = 'lessons'

    lesson_id = db.Column(db.Integer, primary_key=True)
    lesson_date = db.Column(db.Date)
    time_frame = db.Column(db.String)
    block_key = db.Column(db.String)   # <— ADD THIS
    client = db.Column(db.String)
    horse = db.Column(db.String)
    adjust = db.Column(db.Integer, default=0)
    carry_fwd = db.Column(db.Float)
    payment = db.Column(db.Float)
    price_pl = db.Column(db.Float)
    attendance = db.Column(db.String)
    balance = db.Column(db.Float)
    lesson_notes = db.Column(db.Text)
    lesson_type = db.Column(db.String)
    group_priv = db.Column(db.String)
    blockends = db.Column(db.Date)
    lesson_no = db.Column(db.Text)
    freq = db.Column(db.String(2))
    voucher_number = db.Column(db.String(32))
    course_code = db.Column(db.String)



class TeacherHorse(db.Model):
    __tablename__ = 'teacher_horse'

    id = db.Column(db.Integer, primary_key=True)
    date = db.Column(db.Date, nullable=False)
    block_key = db.Column(db.String(50), nullable=False)
    horse1 = db.Column(db.String(100))
    horse2 = db.Column(db.String(100))

class TeacherSlot(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    lesson_date = db.Column(db.Date, nullable=False)
    slot_number = db.Column(db.Integer, nullable=False)
    teacher_name = db.Column(db.String(50))


class Users(db.Model, UserMixin):
    __tablename__ = "users"

    user_id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(50), unique=True, nullable=False)
    password_hash = db.Column(db.Text, nullable=False)
    active = db.Column(db.Boolean, default=True)
    role = db.Column(db.String(20), default="management")

    # Flask-Login requires get_id() to return a string
    def get_id(self):
        return str(self.user_id)

    # Tie Flask-Login's is_active to your DB field
    @property
    def is_active(self):
        return self.active


class LessonBlockTag(db.Model):
    __tablename__ = 'lesson_block_tags'
    id = db.Column(db.Integer, primary_key=True)
    lesson_date = db.Column(db.Date, nullable=False)
    time_range = db.Column(db.String(20), nullable=False)  # e.g. '08:00 - 09:00'
    lesson_type = db.Column(db.String(50), nullable=False)
    group_priv = db.Column(db.String(20))
    teacher_tags = db.Column(db.Text)  # e.g. 'T1,T2,T4'

    # New fields for explicit teacher names
    teacher1 = db.Column(db.String(50))  # Name for T1
    teacher2 = db.Column(db.String(50))  # Name for T2
    teacher3 = db.Column(db.String(50))  # Name for T3
    teacher4 = db.Column(db.String(50))  # Name for T4
    teacher5 = db.Column(db.String(50))  # Name for T5


class TeacherGridOverride(db.Model):
    __tablename__ = 'teacher_grid_overrides'

    id = db.Column(db.Integer, primary_key=True)
    override_date = db.Column(db.Date, nullable=False)
    time_label = db.Column(db.String(20), nullable=False)   # e.g. "10:30"
    teacher_index = db.Column(db.Integer, nullable=False)   # 1–5
    state = db.Column(db.Integer, nullable=False)           # 0=green, 1=red, 2=break
    updated_at = db.Column(db.DateTime, server_default=db.func.now())

    __table_args__ = (
        db.UniqueConstraint('override_date', 'time_label', 'teacher_index'),
    )


class LegacyAccountMap(db.Model):
    __tablename__ = "legacy_account_map"

    id = db.Column(db.Integer, primary_key=True)

    legacy_table = db.Column(db.String(50), nullable=False)
    legacy_id = db.Column(db.Integer, nullable=False)

    account_id = db.Column(db.Integer, db.ForeignKey("accounts.id"), nullable=False)


class AccountEmployeeMap(db.Model):
    __tablename__ = "account_employee_map"

    id = db.Column(db.Integer, primary_key=True)

    # The STAFF account (employee)
    employee_id = db.Column(db.Integer, db.ForeignKey("account.id"), nullable=False)

    # The LOGIN account (PIN user)
    account_id = db.Column(db.Integer, db.ForeignKey("account.id"), nullable=False)

    # ❌ Do NOT define relationships unless you have foreign keys like client_id, horse_id, etc.
    # Remove these:
    # client = db.relationship('Client', backref='lessons')
    # horse = db.relationship('Horse', backref='lessons')
    # teacher = db.relationship('Teacher', backref='lessons')
    # time = db.relationship('Time', backref='lessons')

