from flask import Blueprint, render_template, redirect, url_for, request, flash, abort
from flask_login import login_required, current_user
from flask import current_app
from datetime import datetime, date, timedelta
from extensions import db
from auth.permissions import admin_required, is_coordinator, is_caterer

from utils.sms import send_sms
from weddings.models.appointments import Appointment
from weddings.models.appointment_day import AppointmentDay
from weddings.models.appointment_time import AppointmentTime
from weddings.models.appointment_blockout import AppointmentBlockout
from weddings.models.appointment_slot import AppointmentSlot
from weddings.models.appointment_template import AppointmentTemplate
from weddings.models.appointment_slot_blockouts import AppointmentSlotBlockout
from weddings.models import (
    InspirationCategory,
    InspirationItem,
    InspirationPhoto
)
from weddings.models.wedding_planning_form import WeddingPlanningForm
from weddings.models.wedding_timeline_event import WeddingTimelineEvent


from weddings.models.wedding_terms_acceptance import (
    WeddingTermsAcceptance
)
from weddings.models.wedding import Wedding
from weddings.models.staff_assignment import WeddingStaffAssignment
from weddings.models.job_list_instance import JobListInstance
from weddings.models.job_list_master import JobListMaster
from weddings.models.timeline import WeddingTimeline
from weddings.models.detail_template import WeddingDetailLibrary
from weddings.models.caterer import Caterer
from weddings.emailer import send_email

from werkzeug.utils import secure_filename
import os
import requests



hub_bp = Blueprint('hub', __name__, url_prefix='/weddings')


# ---------------------------------------------------------
# MASTER PAGE – ALL WEDDINGS
# ---------------------------------------------------------

@hub_bp.route('/')
@login_required
def weddings_master():

    if current_user.role not in ['admin', 'management']:
        abort(403)

    weddings = Wedding.query.filter(
        Wedding.booking_status.notin_([
            "archived",
            "cancelled",
            "postponed"
        ])
    ).order_by(
        Wedding.wedding_date.asc(),
        Wedding.start_time.asc()
    ).all()

    for w in weddings:

        planning = WeddingPlanningForm.query.filter_by(
            wedding_id=w.id
        ).first()

        if planning:

            adults = planning.guest_adults or 0
            children = planning.guest_children or 0

            w.display_pax = adults + children

        else:

            w.display_pax = w.est_guests

    return render_template(
        'weddings/master.html',
        weddings=weddings
    )

@hub_bp.route('/<int:wedding_id>/hub')
@login_required
def wedding_hub(wedding_id):

    w = Wedding.query.get_or_404(wedding_id)

    # Optional: restrict access
    if current_user.role not in ['admin', 'management', 'coordinator', 'manager']:
        abort(403)

    return render_template('weddings/hub.html', wedding=w)

@hub_bp.route(
    '/<int:wedding_id>/planning',
    methods=['GET', 'POST']
)
@login_required
def wedding_planning_form(wedding_id):

    wedding = Wedding.query.get_or_404(wedding_id)

    planning = WeddingPlanningForm.query.filter_by(
        wedding_id=wedding.id
    ).first()

    if not planning:

        planning = WeddingPlanningForm(
            wedding_id=wedding.id,
            guest_adults=wedding.est_guests
        )

        db.session.add(planning)
        db.session.commit()

    if request.method == 'POST':

        planning.guest_adults = (
            request.form.get('guest_adults') or 0
        )

        planning.guest_children = (
            request.form.get('guest_children') or 0
        )

        planning.vendor_meals = (
            request.form.get('vendor_meals') or 0
        )

        # ADD THIS HERE

        planning.additional_information = (
            request.form.get(
                'additional_information'
            ) or ''
        )

        planning.ceremony_at_cherbon = (
            request.form.get(
                'ceremony_at_cherbon'
            ) == 'yes'
        )

        planning.ceremony_location = (
            request.form.get(
                'ceremony_location'
            ) or ''
        )

        planning.americana_extra_chairs = (
            request.form.get(
                'americana_extra_chairs'
            ) or 0
        )

        planning.sound_system_required = (
            request.form.get(
                'sound_system_required'
            ) == 'yes'
        )

        planning.registry_table_required = (
            request.form.get(
                'registry_table_required'
            ) == 'yes'
        )

        planning.ceremony_chair_type = (
            request.form.get(
                'ceremony_chair_type'
            ) or 'Americana'
        )

        planning.tiffany_chair_count = (
            request.form.get(
                'tiffany_chair_count'
            ) or 0
        )

        planning.fresh_petal_confetti = (
            request.form.get(
                'fresh_petal_confetti'
            ) == 'yes'
        )

        db.session.commit()

        flash(
            'Wedding planning information updated successfully.',
            'success'
        )

        return redirect(
            url_for(
                'hub.wedding_planning_form',
                wedding_id=wedding.id
            )
        )

    return render_template(
        'weddings/wedding_planning_form.html',
        wedding=wedding,
        planning=planning
    )


@hub_bp.route('/postponed')
@login_required
def postponed_weddings():

    if current_user.role not in ['admin', 'management']:
        abort(403)

    postponed = Wedding.query.filter(
        Wedding.booking_status == "postponed"
    ).order_by(
        Wedding.wedding_date.asc()
    ).all()

    return render_template('weddings/postponed.html', weddings=postponed)


# ---------------------------------------------------------
# APPOINTMENTS DASHBOARD
# ---------------------------------------------------------

@hub_bp.route('/admin/appointments-dashboard')
@login_required
def appointments_dashboard():

    if current_user.role not in ['admin', 'management']:
        abort(403)

    bookings_count = Appointment.query.filter(
        Appointment.status == 'booked'
    ).count()

    pipeline_count = Appointment.query.filter(
        Appointment.status == 'quoted'
    ).count()

    return render_template(
        'weddings/appointments_dashboard.html',
        bookings_count=bookings_count,
        pipeline_count=pipeline_count
    )


@hub_bp.route('/<int:wedding_id>/postpone', methods=['POST'])
@login_required
def postpone_wedding(wedding_id):
    w = Wedding.query.get_or_404(wedding_id)

    if current_user.role not in ['admin', 'management']:
        abort(403)

    w.booking_status = "postponed"
    w.postponed_at = datetime.now()

    db.session.commit()

    flash("Wedding postponed. It will appear in the Postponed Weddings list.", "warning")
    return redirect(url_for('hub.wedding_hub', wedding_id=wedding_id))




@hub_bp.route('/archived')
@login_required
def archived_weddings():

    if current_user.role not in ['admin', 'management']:
        abort(403)

    archived = Wedding.query.filter(
        Wedding.booking_status.in_(["archived", "cancelled"])
    ).order_by(
        Wedding.wedding_date.desc()
    ).all()

    return render_template('weddings/archived.html', weddings=archived)


# ---------------------------------------------------------
# CREATE HOLD (ADMIN ONLY)
# ---------------------------------------------------------
@hub_bp.route('/create_hold', methods=['GET', 'POST'])
@login_required
def create_hold():

    if request.method == 'POST':
        date = request.form.get('hold_date')
        name = request.form.get('hold_name')
        notes = request.form.get('hold_notes')

        # Convert date
        from datetime import datetime
        hold_date = datetime.strptime(date, "%Y-%m-%d").date()

        # Check if already booked or held
        existing = Wedding.query.filter_by(wedding_date=hold_date).first()
        if existing:
            flash("This date already has a booking or hold.", "danger")
            return redirect(url_for('hub.create_hold'))

        # Create hold entry
        w = Wedding(
            wedding_date=hold_date,
            is_hold=True,
            hold_name=name,
            hold_notes=notes,
            hold_created_at=datetime.now(),
            booking_status="hold"
        )

        db.session.add(w)
        db.session.commit()

        flash("Hold created.", "success")
        return redirect(url_for('hub.weddings_master'))

    return render_template('weddings/create_hold.html')

@hub_bp.route('/<int:wedding_id>/archive', methods=['POST'])
@login_required
def archive_wedding(wedding_id):
    w = Wedding.query.get_or_404(wedding_id)

    if current_user.role not in ['admin', 'management']:
        abort(403)

    w.booking_status = "archived"
    w.archived_at = datetime.now()

    db.session.commit()

    flash("Wedding archived successfully.", "info")
    return redirect(url_for('hub.wedding_hub', wedding_id=wedding_id))


@hub_bp.route('/<int:wedding_id>/cancel', methods=['POST'])
@login_required
def cancel_wedding(wedding_id):
    w = Wedding.query.get_or_404(wedding_id)

    if current_user.role not in ['admin', 'management']:
        abort(403)

    w.booking_status = "cancelled"
    w.cancelled_at = datetime.now()

    db.session.commit()

    flash("Wedding cancelled successfully.", "warning")
    return redirect(url_for('hub.wedding_hub', wedding_id=wedding_id))


# ---------------------------------------------------------
# ADMIN: SLOT DASHBOARD
# ---------------------------------------------------------

@hub_bp.route('/admin/slots')
@login_required
def appointment_slots():

    if current_user.role not in ['admin', 'management']:
        abort(403)

    slots = AppointmentSlot.query.filter(
        AppointmentSlot.appointment_date >= date.today()
    ).order_by(
        AppointmentSlot.appointment_date.asc(),
        AppointmentSlot.appointment_time.asc()
    ).all()

    return render_template(
        'weddings/appointment_slots.html',
        slots=slots
    )

# ---------------------------------------------------------
# REMOVE HOLD (ADMIN ONLY)
# ---------------------------------------------------------
@hub_bp.route('/<int:wedding_id>/remove_hold', methods=['POST'])
@login_required
def remove_hold(wedding_id):

    w = Wedding.query.get_or_404(wedding_id)

    if not w.is_hold:
        flash("This is not a hold.", "danger")
        return redirect(url_for('hub.wedding_hub', wedding_id=wedding_id))

    # Convert hold back to pending admin booking
    w.is_hold = False
    w.booking_status = "pending_admin"
    w.hold_name = None
    w.hold_notes = None
    w.hold_created_at = None
    w.hold_expires_at = None

    db.session.commit()

    flash("Hold removed.", "success")
    return redirect(url_for('hub.wedding_hub', wedding_id=wedding_id))

# ---------------------------------------------------------
# INCOMING T&C QUEUE (ADMIN ONLY)
# ---------------------------------------------------------

@hub_bp.route('/incoming-tc')
@login_required
def incoming_tc():

    incoming = (
        WeddingTermsAcceptance.query
        .order_by(
            WeddingTermsAcceptance.created_at.desc()
        )
        .all()
    )

    return render_template(
        'weddings/incoming.html',
        incoming=incoming
    )



@hub_bp.route('/incoming')
@login_required
def incoming_queue():

    incoming = Wedding.query.filter(
        Wedding.booking_status == "pending_admin",
        Wedding.is_hold == False
    ).order_by(Wedding.submission_date.desc()).all()

    return render_template(
        'weddings/incoming.html',
        incoming=incoming
    )


# ---------------------------------------------------------
# NOTIFY DECORATOR
# ---------------------------------------------------------
@hub_bp.route('/<int:wedding_id>/notify/decorator')
@login_required
def notify_decorator(wedding_id):

    w = Wedding.query.get_or_404(wedding_id)
    w.decorator_notified_at = datetime.now()

    if w.booking_status == "approved":
        w.booking_status = "vendor_notified"

    db.session.commit()

    flash("Decorator notified.", "success")
    return redirect(url_for('hub.wedding_hub', wedding_id=wedding_id))


# ---------------------------------------------------------
# NOTIFY COORDINATOR
# ---------------------------------------------------------
@hub_bp.route('/<int:wedding_id>/notify/coordinator')
@login_required
def notify_coordinator(wedding_id):

    w = Wedding.query.get_or_404(wedding_id)
    w.coordinator_notified_at = datetime.now()

    if w.booking_status == "approved":
        w.booking_status = "vendor_notified"

    db.session.commit()

    flash("Coordinator notified.", "success")
    return redirect(url_for('hub.wedding_hub', wedding_id=wedding_id))


# ---------------------------------------------------------
# NOTIFY STAFF
# ---------------------------------------------------------
@hub_bp.route('/<int:wedding_id>/notify/staff')
@login_required
def notify_staff(wedding_id):

    w = Wedding.query.get_or_404(wedding_id)
    w.staff_notified_at = datetime.now()

    if w.booking_status == "approved":
        w.booking_status = "vendor_notified"

    db.session.commit()

    flash("Staff notified.", "success")
    return redirect(url_for('hub.wedding_hub', wedding_id=wedding_id))



@hub_bp.route('/<int:wedding_id>/confirm/decorator')
def confirm_decorator(wedding_id):

    w = Wedding.query.get_or_404(wedding_id)
    w.decorator_confirmed_at = datetime.now()

    if all([
        w.caterer_confirmed_at,
        w.decorator_confirmed_at,
        w.coordinator_confirmed_at,
        w.staff_confirmed_at
    ]):
        w.booking_status = "vendor_confirmed"

    db.session.commit()

    return render_template('vendor/confirm.html', wedding=w)


# ---------------------------------------------------------
# CONFIRM: CATERER
# ---------------------------------------------------------
@hub_bp.route('/<int:wedding_id>/confirm/caterer')
def confirm_caterer(wedding_id):

    w = Wedding.query.get_or_404(wedding_id)
    w.caterer_confirmed_at = datetime.now()

    if all([
        w.caterer_confirmed_at,
        w.decorator_confirmed_at,
        w.coordinator_confirmed_at,
        w.staff_confirmed_at
    ]):
        w.booking_status = "vendor_confirmed"

    db.session.commit()

    return render_template('vendor/confirm.html', wedding=w)

# ---------------------------------------------------------
# CONFIRM: COORDINATOR
# ---------------------------------------------------------
@hub_bp.route('/<int:wedding_id>/confirm/coordinator')
def confirm_coordinator(wedding_id):

    w = Wedding.query.get_or_404(wedding_id)
    w.coordinator_confirmed_at = datetime.now()

    if all([
        w.caterer_confirmed_at,
        w.decorator_confirmed_at,
        w.coordinator_confirmed_at,
        w.staff_confirmed_at
    ]):
        w.booking_status = "vendor_confirmed"

    db.session.commit()

    return render_template('vendor/confirm.html', wedding=w)

# ---------------------------------------------------------
# CONFIRM: STAFF
# ---------------------------------------------------------

@hub_bp.route('/<int:wedding_id>/confirm/staff')
def confirm_staff(wedding_id):

    w = Wedding.query.get_or_404(wedding_id)
    w.staff_confirmed_at = datetime.now()

    if all([
        w.caterer_confirmed_at,
        w.decorator_confirmed_at,
        w.coordinator_confirmed_at,
        w.staff_confirmed_at
    ]):
        w.booking_status = "vendor_confirmed"

    db.session.commit()

    return render_template('vendor/confirm.html', wedding=w)


# ---------------------------------------------------------
# DECLINE: ALL
# ---------------------------------------------------------
@hub_bp.route('/<int:wedding_id>/decline/caterer')
def decline_caterer(wedding_id):

    w = Wedding.query.get_or_404(wedding_id)
    w.caterer_confirmed_at = None
    w.booking_status = "vendor_declined"

    db.session.commit()

    return render_template('vendor/decline.html', wedding=w)

@hub_bp.route('/<int:wedding_id>/decline/decorator')
def decline_decorator(wedding_id):

    w = Wedding.query.get_or_404(wedding_id)
    w.decorator_confirmed_at = None
    w.booking_status = "vendor_declined"

    db.session.commit()

    return render_template('vendor/decline.html', wedding=w)

@hub_bp.route('/<int:wedding_id>/decline/coordinator')
def decline_coordinator(wedding_id):

    w = Wedding.query.get_or_404(wedding_id)
    w.coordinator_confirmed_at = None
    w.booking_status = "vendor_declined"

    db.session.commit()

    return render_template('vendor/decline.html', wedding=w)

@hub_bp.route('/<int:wedding_id>/decline/staff')
def decline_staff(wedding_id):

    w = Wedding.query.get_or_404(wedding_id)
    w.staff_confirmed_at = None
    w.booking_status = "vendor_declined"

    db.session.commit()

    return render_template('vendor/decline.html', wedding=w)



# ---------------------------------------------------------
# NOTIFY CATERER
# ---------------------------------------------------------

@hub_bp.route('/<int:wedding_id>/notify/caterer')
@login_required
def notify_caterer(wedding_id):

    w = Wedding.query.get_or_404(wedding_id)
    w.caterer_notified_at = datetime.now()

    if w.booking_status == "approved":
        w.booking_status = "vendor_notified"

    db.session.commit()

    subject = f"Cherbon Waters – Wedding Notification ({w.bride_name} & {w.groom_name})"
    body = f"""
Hello,

You have been assigned as the caterer for the following wedding at Cherbon Waters:

Bride & Groom: {w.bride_name} & {w.groom_name}
Date: {w.wedding_date.strftime('%d/%m/%Y')}
Start Time: {w.start_time}
Estimated Guests: {w.est_guests}
Event Type: {w.event_type}
Other Information: {w.other_information or 'None provided'}

Please confirm your availability:

Confirm: https://cherbonwaters.com.au/weddings/{w.id}/confirm/caterer
Decline: https://cherbonwaters.com.au/weddings/{w.id}/decline/caterer

Thank you,
Cherbon Waters Management
"""

    send_email(w.caterer.email, subject, body)

    flash("Caterer notified.", "success")
    return redirect(url_for('hub.wedding_hub', wedding_id=wedding_id))



# ---------------------------------------------------------
# ADMIN: LIST ALL APPOINTMENTS
# ---------------------------------------------------------

@hub_bp.route('/admin/appointments')
@login_required
def appointments_admin():
    if current_user.role not in ['admin', 'management']:
        abort(403)

    appts = Appointment.query.filter(
        Appointment.status.in_([
            'booked',
            'viewed'
        ])
    ).order_by(
        Appointment.day.asc(),
        Appointment.time_label.asc()
    ).all()

    return render_template('weddings/appointments_admin.html', appointments=appts)

@hub_bp.route(
    '/admin/appointments/<int:appt_id>/cancel',
    methods=['POST']
)
@login_required
def appointment_cancel(appt_id):

    if current_user.role not in [
        'admin',
        'management'
    ]:
        abort(403)

    appt = Appointment.query.get_or_404(
        appt_id
    )

    print(
        f"BEFORE: {appt.status}"
    )

    appt.status = 'cancelled'

    print(
        f"AFTER: {appt.status}"
    )

    db.session.commit()

    flash(
        'Appointment cancelled.',
        'success'
    )

    return redirect(
        url_for('hub.appointments_admin')
    )

# ---------------------------------------------------------
# ADMIN: MARK VIEWED
# ---------------------------------------------------------

@hub_bp.route('/admin/appointments/<int:appt_id>/viewed', methods=['POST'])
@login_required
def appointment_mark_viewed(appt_id):
    if current_user.role not in ['admin', 'management']:
        abort(403)

    appt = Appointment.query.get_or_404(appt_id)
    appt.status = 'viewed'
    db.session.commit()

    flash("Appointment marked as viewed.", "info")
    return redirect(url_for('hub.appointments_admin'))


# ---------------------------------------------------------
# ADMIN: SEND FOLLOW-UP PDF
# ---------------------------------------------------------

@hub_bp.route(
    '/admin/appointments/<int:appt_id>/send_followup',
    methods=['POST']
)
@login_required
def appointment_send_followup(appt_id):

    if current_user.role not in ['admin', 'management']:
        abort(403)

    appt = Appointment.query.get_or_404(appt_id)

    portal_url = "https://www.cherbonwaters.com.au/viewing-pack"

    # Send SMS

    send_sms(
        appt.phone,
        f"Hi {appt.name}, thanks for visiting Cherbon Waters.\n\n"
        f"Ready for the next step?\n\n"
        f"View our Wedding Information Portal, Terms & Conditions "
        f"and booking information here:\n\n"
        f"{portal_url}"
    )

    # Send Email

    if appt.email:

        email_body = f"""
Dear {appt.name},

Thank you for visiting Cherbon Waters.

We hope your viewing gave you a feel for the relaxed atmosphere,
natural beauty and unique charm that make Cherbon Waters such a
special wedding destination.

If you are ready to take the next step, you can view our Wedding
Information Portal, Terms & Conditions and booking information using
the link below:

{portal_url}

The portal contains everything you need should you wish to proceed
with securing your wedding date.

If you have any questions at all, please don't hesitate to contact us.

Warm regards,

Steve
Cherbon Waters Administration
weddings@cherbonwaters.com.au
"""

        send_email(
            appt.email,
            "Thank You For Visiting Cherbon Waters",
            email_body
        )

    appt.status = 'quoted'

    db.session.commit()

    flash(
        "Follow-up SMS and email sent.",
        "success"
    )

    return redirect(
        url_for('hub.appointments_admin')
    )

# ---------------------------------------------------------
# ADMIN: ADD SLOT
# ---------------------------------------------------------

@hub_bp.route('/admin/slots/add', methods=['GET', 'POST'])
@login_required
def appointment_slot_add():

    if current_user.role not in ['admin', 'management']:
        abort(403)

    if request.method == 'POST':

        slot = AppointmentSlot(
            appointment_date=datetime.strptime(
                request.form['appointment_date'],
                '%Y-%m-%d'
            ).date(),

            appointment_time=request.form['appointment_time'],

            is_available=('is_available' in request.form)
        )

        db.session.add(slot)
        db.session.commit()

        flash("Appointment slot created.", "success")

        return redirect(url_for('hub.appointment_slots'))

    return render_template(
        'weddings/appointment_slot_add.html',
        today=date.today().isoformat()
    )


@hub_bp.route('/admin/appointments/schedule', methods=['GET', 'POST'])
@login_required
def appointments_schedule():
    if current_user.role not in ['admin', 'management']:
        abort(403)

    from datetime import date, timedelta

    # Range: next 30 days
    today = date.today()
    end = today + timedelta(days=30)

    days = AppointmentDay.query.filter(
        AppointmentDay.day >= today,
        AppointmentDay.day <= end
    ).order_by(AppointmentDay.day.asc()).all()

    # Ensure days exist for range
    existing_dates = {d.day for d in days}
    for i in range(31):
        d = today + timedelta(days=i)
        if d not in existing_dates:
            new_day = AppointmentDay(day=d, is_open=False)
            db.session.add(new_day)
            days.append(new_day)
    db.session.commit()

    # Sort again after inserts
    days = sorted(days, key=lambda d: d.day)

    # Generate 45-min slots if none exist for open days
    default_slots = [
        "9:00 AM", "9:45 AM", "10:30 AM",
        "11:15 AM", "12:00 PM", "12:45 PM",
        "1:30 PM", "2:15 PM", "3:00 PM", "3:45 PM"
    ]

    for d in days:
        if d.is_open and not d.times:
            for label in default_slots:
                db.session.add(AppointmentTime(day=d, time_label=label, is_available=True))
    db.session.commit()

    # Blockouts for display
    blockouts = AppointmentBlockout.query.order_by(
        AppointmentBlockout.start_date.asc()
    ).all()

    return render_template(
        'weddings/appointments_schedule.html',
        days=days,
        blockouts=blockouts
    )

@hub_bp.route('/admin/appointments/day/<int:day_id>/toggle', methods=['POST'])
@login_required
def appointments_toggle_day(day_id):
    if current_user.role not in ['admin', 'management']:
        abort(403)

    d = AppointmentDay.query.get_or_404(day_id)
    d.is_open = not d.is_open
    db.session.commit()

    flash("Day availability updated.", "info")
    return redirect(url_for('hub.appointments_schedule'))


@hub_bp.route('/admin/appointments/time/<int:time_id>/toggle', methods=['POST'])
@login_required
def appointments_toggle_time(time_id):
    if current_user.role not in ['admin', 'management']:
        abort(403)

    t = AppointmentTime.query.get_or_404(time_id)
    t.is_available = not t.is_available
    db.session.commit()

    flash("Time slot updated.", "info")
    return redirect(url_for('hub.appointments_schedule'))


@hub_bp.route('/admin/appointments/blockout', methods=['POST'])
@login_required
def appointments_blockout():
    if current_user.role not in ['admin', 'management']:
        abort(403)

    from datetime import datetime

    start = request.form['start_date']
    end = request.form['end_date']
    reason = request.form.get('reason', '')

    start_date = datetime.strptime(start, "%Y-%m-%d").date()
    end_date = datetime.strptime(end, "%Y-%m-%d").date()

    b = AppointmentBlockout(
        start_date=start_date,
        end_date=end_date,
        reason=reason
    )
    db.session.add(b)

    # Mark days in range as closed
    days = AppointmentDay.query.filter(
        AppointmentDay.day >= start_date,
        AppointmentDay.day <= end_date
    ).all()
    for d in days:
        d.is_open = False

    db.session.commit()

    flash("Blockout range added.", "warning")
    return redirect(url_for('hub.appointments_schedule'))




@hub_bp.route(
    '/admin/appointments/<int:appt_id>/notes',
    methods=['POST']
)
@login_required
def appointment_save_notes(appt_id):

    if current_user.role not in ['admin', 'management']:
        abort(403)

    appt = Appointment.query.get_or_404(appt_id)

    appt.staff_notes = request.form.get(
        'staff_notes',
        ''
    )

    db.session.commit()

    flash(
        "Staff notes saved.",
        "success"
    )

    return redirect(
        request.referrer or
        url_for('hub.appointments_admin')
    )

@hub_bp.route('/admin/appointments/pipeline')
@login_required
def appointments_pipeline():

    if current_user.role not in ['admin', 'management']:
        abort(403)

    appts = Appointment.query.filter(
        Appointment.status == 'quoted'
    ).order_by(
        Appointment.created_at.desc()
    ).all()

    return render_template(
        'weddings/appointments_pipeline.html',
        appointments=appts
    )

@hub_bp.route('/admin/appointments/archive')
@login_required
def appointments_archive():

    if current_user.role not in ['admin', 'management']:
        abort(403)

    appts = Appointment.query.filter(
        Appointment.status == 'closed'
    ).order_by(
        Appointment.created_at.desc()
    ).all()

    return render_template(
        'weddings/appointments_archive.html',
        appointments=appts
    )


@hub_bp.route(
    '/admin/appointments/<int:appt_id>/send_reminder',
    methods=['POST']
)
@login_required
def appointment_send_reminder(appt_id):

    if current_user.role not in ['admin', 'management']:
        abort(403)

    appt = Appointment.query.get_or_404(appt_id)

    send_sms(
        appt.phone,
        f"Hi {appt.name}, just checking in following your "
        f"Cherbon Waters viewing. If you'd like to discuss "
        f"available dates, pricing or next steps, please "
        f"contact Jenny on 0405 184 280."
    )

    flash(
        "Reminder SMS sent.",
        "success"
    )

    return redirect(
        url_for('hub.appointments_pipeline')
    )

@hub_bp.route(
    '/admin/appointments/<int:appt_id>/close',
    methods=['POST']
)
@login_required
def appointment_close(appt_id):

    if current_user.role not in ['admin', 'management']:
        abort(403)

    appt = Appointment.query.get_or_404(appt_id)

    appt.status = 'closed'

    appt.close_reason = request.form.get(
        'close_reason',
        'Other'
    )

    db.session.commit()

    flash(
        "Lead closed.",
        "success"
    )

    return redirect(
        url_for('hub.appointments_pipeline')
    )

@hub_bp.route('/admin/appointment-templates')
@login_required
def appointment_templates():

    if current_user.role not in ['admin', 'management']:
        abort(403)

    templates = AppointmentTemplate.query.order_by(
        AppointmentTemplate.weekday.asc(),
        AppointmentTemplate.appointment_time.asc()
    ).all()

    return render_template(
        'weddings/appointment_templates.html',
        templates=templates
    )

@hub_bp.route(
    '/admin/appointment-templates/add',
    methods=['POST']
)
@login_required
def appointment_template_add():

    if current_user.role not in ['admin', 'management']:
        abort(403)

    t = AppointmentTemplate(
        weekday=int(request.form['weekday']),
        appointment_time=request.form['appointment_time']
    )

    db.session.add(t)
    db.session.commit()

    flash(
        "Template added.",
        "success"
    )

    return redirect(
        url_for('hub.appointment_templates')
    )

@hub_bp.route(
    '/admin/appointment-templates/<int:template_id>/delete',
    methods=['POST']
)
@login_required
def appointment_template_delete(template_id):

    if current_user.role not in ['admin', 'management']:
        abort(403)

    t = AppointmentTemplate.query.get_or_404(
        template_id
    )

    db.session.delete(t)

    db.session.commit()

    flash(
        "Template deleted.",
        "info"
    )

    return redirect(
        url_for('hub.appointment_templates')
    )


# ---------------------------------------------------------
# VIEWING APPOINTMENTS (PUBLIC + ADMIN)
# ---------------------------------------------------------

@hub_bp.route('/appointments', methods=['GET'])
def appointments_public():

    notice_cutoff = datetime.now() + timedelta(hours=12)

    all_slots = AppointmentSlot.query.filter(
        AppointmentSlot.is_available == True
    ).order_by(
        AppointmentSlot.appointment_date.asc(),
        AppointmentSlot.appointment_time.asc()
    ).all()

    slots = []

    for slot in all_slots:

        slot_dt = datetime.strptime(
            f"{slot.appointment_date} {slot.appointment_time}",
            "%Y-%m-%d %H:%M"
        )

        if slot_dt >= notice_cutoff:
            slots.append(slot)

    return render_template(
        'weddings/appointments_public.html',
        slots=slots
    )


@hub_bp.route('/appointments-v2')
def appointments_public_v2():

    templates = AppointmentTemplate.query.filter_by(
        is_active=True
    ).order_by(
        AppointmentTemplate.weekday,
        AppointmentTemplate.appointment_time
    ).all()

    today = date.today()

    end_date = today + timedelta(days=28)

    notice_cutoff = datetime.now() + timedelta(hours=12)

    generated_slots = []
    generated_keys = set()

    current_day = today

    # --------------------------------------------------
    # TEMPLATE GENERATED SLOTS
    # --------------------------------------------------

    while current_day <= end_date:

        for template in templates:

            if current_day.weekday() != template.weekday:
                continue

            blocked = AppointmentBlockout.query.filter(
                AppointmentBlockout.start_date <= current_day,
                AppointmentBlockout.end_date >= current_day
            ).first()

            if blocked:
                continue

            slot_blocked = AppointmentSlotBlockout.query.filter_by(
                appointment_date=current_day,
                appointment_time=template.appointment_time
            ).first()

            if slot_blocked:
                continue

            booking = Appointment.query.filter(
                Appointment.day == current_day,
                Appointment.time_label == template.appointment_time,
                Appointment.status != 'cancelled'
            ).first()

            if booking:
                continue

            slot_dt = datetime.combine(
                current_day,
                datetime.strptime(
                    template.appointment_time,
                    "%H:%M"
                ).time()
            )

            if slot_dt < notice_cutoff:
                continue

            slot_key = (
                current_day,
                template.appointment_time
            )

            if slot_key in generated_keys:
                continue

            generated_slots.append(
                {
                    "id": 0,
                    "appointment_date": current_day,
                    "appointment_time": template.appointment_time
                }
            )

            generated_keys.add(slot_key)

        current_day += timedelta(days=1)

    # --------------------------------------------------
    # MANUAL EXTRA VIEWING SLOTS
    # --------------------------------------------------

    extra_slots = AppointmentSlot.query.filter(
        AppointmentSlot.is_available == True,
        AppointmentSlot.appointment_date >= today
    ).all()

    for slot in extra_slots:

        blocked = AppointmentBlockout.query.filter(
            AppointmentBlockout.start_date <= slot.appointment_date,
            AppointmentBlockout.end_date >= slot.appointment_date
        ).first()

        if blocked:
            continue

        slot_blocked = AppointmentSlotBlockout.query.filter_by(
            appointment_date=slot.appointment_date,
            appointment_time=slot.appointment_time
        ).first()

        if slot_blocked:
            continue

        booking = Appointment.query.filter(
            Appointment.day == slot.appointment_date,
            Appointment.time_label == slot.appointment_time,
            Appointment.status != 'cancelled'
        ).first()

        if booking:
            continue

        slot_dt = datetime.combine(
            slot.appointment_date,
            datetime.strptime(
                slot.appointment_time,
                "%H:%M"
            ).time()
        )

        if slot_dt < notice_cutoff:
            continue

        slot_key = (
            slot.appointment_date,
            slot.appointment_time
        )

        if slot_key in generated_keys:
            continue

        generated_slots.append(
            {
                "id": slot.id,
                "appointment_date": slot.appointment_date,
                "appointment_time": slot.appointment_time
            }
        )

        generated_keys.add(slot_key)

    # --------------------------------------------------
    # SORT EVERYTHING
    # --------------------------------------------------

    generated_slots.sort(
        key=lambda s: (
            s["appointment_date"],
            s["appointment_time"]
        )
    )

    return render_template(
        'weddings/appointments_public_v2.html',
        slots=generated_slots
    )

@hub_bp.route('/appointments/book/<int:slot_id>',
              methods=['GET', 'POST'])
def book_viewing(slot_id):

    slot = AppointmentSlot.query.get_or_404(slot_id)

    if not slot.is_available:

        flash(
            "Sorry, this viewing appointment is no longer available.",
            "warning"
        )

        return redirect(
            url_for('hub.appointments_public')
        )

    if request.method == 'POST':

        appt = Appointment(
            name=request.form['name'],
            email=request.form['email'],
            phone=request.form['phone'],
            day=slot.appointment_date,
            time_label=slot.appointment_time
        )

        db.session.add(appt)

        slot.is_available = False

        db.session.commit()

        try:

            h, m = map(int, slot.appointment_time.split(':'))

            formatted_time = (
                f"{((h - 1) % 12) + 1}:{m:02d} "
                f"{'AM' if h < 12 else 'PM'}"
            )

            send_sms(
                appt.phone,
                f"Hi {appt.name}, your Cherbon Waters viewing is confirmed "
                f"for {slot.appointment_date.strftime('%d/%m/%Y')} "
                f"at {formatted_time}."
            )

        except Exception as e:

            print(f"SMS FAILED: {e}")

        return render_template(
            'weddings/appointments_thankyou.html',
            appointment=appt
        )

    return render_template(
        'weddings/book_viewing.html',
        slot=slot
    )


@hub_bp.route(
    '/appointments/book-v2',
    methods=['GET', 'POST']
)
def book_viewing_v2():

    appointment_date = datetime.strptime(
        request.args['appointment_date'],
        '%Y-%m-%d'
    ).date()

    appointment_time = request.args[
        'appointment_time'
    ]

    existing = Appointment.query.filter_by(
        day=appointment_date,
        time_label=appointment_time
    ).first()

    if existing:

        flash(
            "Sorry, this viewing appointment is no longer available.",
            "warning"
        )

        return redirect(
            url_for('hub.appointments_public_v2')
        )

    if request.method == 'POST':

        # Honeypot anti-spam

        if request.form.get('website'):
            abort(400)

        # Cloudflare Turnstile verification

        turnstile_token = request.form.get(
            'cf-turnstile-response'
        )

        verify = requests.post(
            'https://challenges.cloudflare.com/turnstile/v0/siteverify',
            data={
                'secret': current_app.config[
                    'TURNSTILE_SECRET_KEY'
                ],
                'response': turnstile_token
            }
        )

        result = verify.json()

        if not result.get('success'):

            flash(
                'Security verification failed. Please try again.',
                'warning'
            )

            return redirect(request.url)

        clean_name = " ".join(
            request.form['name'].split()
        ).title()

        appt = Appointment(
            name=clean_name,
            email=request.form['email'],
            phone=request.form['phone'],
            day=appointment_date,
            time_label=appointment_time
        )

        db.session.add(appt)

        db.session.commit()

        admin_body = f"""
New Viewing Appointment Booked

Name: {appt.name}
Email: {appt.email}
Phone: {appt.phone}

Date: {appointment_date.strftime('%d/%m/%Y')}
Time: {appointment_time}
"""

        print("REACHED EMAIL SECTION")

        try:

            send_email(
                "weddings@cherbonwaters.com.au",
                f"New Viewing Appointment - {appt.name}",
                admin_body
            )

            print("EMAIL SENT")

        except Exception as e:

            print(
                f"ADMIN EMAIL FAILED: {e}"
            )
        try:

            h, m = map(
                int,
                appointment_time.split(':')
            )

            formatted_time = (
                f"{((h - 1) % 12) + 1}:{m:02d} "
                f"{'AM' if h < 12 else 'PM'}"
            )

            send_sms(
                appt.phone,
                f"Hi {appt.name}, your Cherbon Waters "
                f"viewing is confirmed for "
                f"{appointment_date.strftime('%d/%m/%Y')} "
                f"at {formatted_time}."
            )

        except Exception as e:

            print(
                f"SMS FAILED: {e}"
            )

        return render_template(
            'weddings/appointments_thankyou.html',
            appointment=appt
        )

    return render_template(
        'weddings/book_viewing_v2.html',
        appointment_date=appointment_date,
        appointment_time=appointment_time,
        turnstile_site_key=current_app.config[
            'TURNSTILE_SITE_KEY'
        ]
    )

@hub_bp.route('/admin/appointment-exceptions')
@login_required
def appointment_exceptions():

    if current_user.role not in ['admin', 'management']:
        abort(403)

    date_blockouts = AppointmentBlockout.query.filter(
        AppointmentBlockout.end_date >= date.today()
    ).order_by(
        AppointmentBlockout.start_date.asc()
    ).all()

    time_blockouts = AppointmentSlotBlockout.query.filter(
        AppointmentSlotBlockout.appointment_date >= date.today()
    ).order_by(
        AppointmentSlotBlockout.appointment_date.asc(),
        AppointmentSlotBlockout.appointment_time.asc()
    ).all()

    return render_template(
        'weddings/appointment_exceptions.html',
        date_blockouts=date_blockouts,
        time_blockouts=time_blockouts
    )


@hub_bp.route(
    '/admin/appointment-exceptions/date-blockout',
    methods=['POST']
)
@login_required
def appointment_date_blockout_add():

    if current_user.role not in ['admin', 'management']:
        abort(403)

    start_date = datetime.strptime(
        request.form['start_date'],
        '%Y-%m-%d'
    ).date()

    end_date = datetime.strptime(
        request.form['end_date'],
        '%Y-%m-%d'
    ).date()

    blockout = AppointmentBlockout(
        start_date=start_date,
        end_date=end_date,
        reason=request.form.get('reason', '')
    )

    db.session.add(blockout)

    db.session.commit()

    flash(
        "Date blockout added.",
        "success"
    )

    return redirect(
        url_for('hub.appointment_exceptions')
    )

@hub_bp.route(
    '/admin/appointment-exceptions/time-blockout',
    methods=['POST']
)
@login_required
def appointment_time_blockout_add():

    if current_user.role not in ['admin', 'management']:
        abort(403)

    appointment_date = datetime.strptime(
        request.form['appointment_date'],
        '%Y-%m-%d'
    ).date()

    blockout = AppointmentSlotBlockout(
        appointment_date=appointment_date,
        appointment_time=request.form['appointment_time'],
        reason=request.form.get('reason', '')
    )

    db.session.add(blockout)

    db.session.commit()

    flash(
        "Time blockout added.",
        "success"
    )

    return redirect(
        url_for('hub.appointment_exceptions')
    )

@hub_bp.route(
    '/admin/appointment-exceptions/date-blockout/<int:blockout_id>/delete',
    methods=['POST']
)
@login_required
def appointment_date_blockout_delete(blockout_id):

    if current_user.role not in ['admin', 'management']:
        abort(403)

    blockout = AppointmentBlockout.query.get_or_404(
        blockout_id
    )

    db.session.delete(blockout)

    db.session.commit()

    flash(
        "Date blockout deleted.",
        "success"
    )

    return redirect(
        url_for('hub.appointment_exceptions')
    )


@hub_bp.route(
    '/admin/appointment-exceptions/time-blockout/<int:blockout_id>/delete',
    methods=['POST']
)
@login_required
def appointment_time_blockout_delete(blockout_id):

    if current_user.role not in ['admin', 'management']:
        abort(403)

    blockout = AppointmentSlotBlockout.query.get_or_404(
        blockout_id
    )

    db.session.delete(blockout)

    db.session.commit()

    flash(
        "Time blockout deleted.",
        "success"
    )

    return redirect(
        url_for('hub.appointment_exceptions')
    )



@hub_bp.route(
    '/terms-and-conditions',
    methods=['GET', 'POST']
)
def terms_and_conditions():

    if request.method == 'POST':

        submission = WeddingTermsAcceptance(

            terms_version='2026_11',

            price_version='2026_11',

            event_date=datetime.strptime(
                request.form['event_date'],
                '%Y-%m-%d'
            ).date(),

            partner_one=request.form.get(
                'partner_one'
            ),

            partner_two=request.form.get(
                'partner_two'
            ),

            primary_email=request.form.get(
                'primary_email'
            ),

            secondary_email=request.form.get(
                'secondary_email'
            ),

            primary_mobile=request.form.get(
                'primary_mobile'
            ),

            secondary_mobile=request.form.get(
                'secondary_mobile'
            ),

            event_type=request.form.get(
                'event_type'
            ),

            food_service=request.form.get(
                'food_service'
            ),

            guest_count=request.form.get(
                'guest_count'
            ) or None,

            start_time=request.form.get(
                'start_time'
            ),

            additional_info=request.form.get(
                'additional_info'
            ),

            agree_terms=(
                'agree_terms' in request.form
            ),

            authority_confirm=(
                'authority_confirm' in request.form
            ),

            acceptance_date=datetime.strptime(
                request.form['acceptance_date'],
                '%Y-%m-%d'
            ).date(),

            full_name=request.form.get(
                'full_name'
            ),

            signature_data=request.form.get(
                'signature_data'
            ),

            photography_package=(
                'photography_package' in request.form
            ),

            celebrant_package=(
                'celebrant_package' in request.form
            ),

            limousine_package=(
                'limousine_package' in request.form
            ),

            status='pending'
        )

        db.session.add(submission)

        db.session.commit()

        email_body = f"""
Dear {submission.partner_one} and {submission.partner_two},

Thank you for taking the time to complete and submit your Terms & Conditions.

We have successfully received your booking information and electronic signature, and your details have now been added to our wedding management system.

To complete your booking please pay:

Ceremony/Garden Hire & Reception/Other events: $2200 (this will come off your final invoice)

Ceremony only events: $1895 (full price prior to options)  

Account Name: Cherbon Waters Equestrian Centre
BSB: 633000
Acc: 133629857

I will issue a receipt once the funds have arrived and cleared. Depending on your bank, this can sometimes take a little longer.

Please remember that I'm here to help throughout the planning process and to answer any questions you may have along the way. Every wedding is unique, and we're happy to assist in creating a day that reflects your individual vision and requirements.

For information regarding setup options, menus, guest numbers, seating plans and other wedding arrangements, please visit:

https://www.cherbonwaters.com.au/wedding-client-info

Feel free to browse through the information at any time, however there is no need to submit any additional details just yet. We will contact you closer to your wedding date when final information is required.

As a guide:

• Approximately 6 weeks before your wedding, I will resend the Wedding Information Form link for your final selections, setup requirements and event details.

• 4 weeks before your wedding, final guest numbers and wedding information are required.

• 3 weeks before your wedding, final payment is due.

• 1 week before your wedding, seating plans are due.

If you have any questions or concerns at any stage, please don't hesitate to contact us.

My job is to make this process as easy as possible for you.

Warm regards,

Steve
Cherbon Waters Administration
weddings@cherbonwaters.com.au
"""

        send_email(
            submission.primary_email,
            "Thank You for Completing Your Terms & Conditions",
            email_body
        )

        admin_body = f"""
New Terms & Conditions Submission

Partners:
{submission.partner_one}
{submission.partner_two}

Event Date:
{submission.event_date}

Guests:
{submission.guest_count}

Primary Email:
{submission.primary_email}

Primary Mobile:
{submission.primary_mobile}

Event Type:
{submission.event_type}

Submission ID:
{submission.id}

Review:
https://cherbonapp.click/weddings/incoming-tc
"""

        send_email(
            "weddings@cherbonwaters.com.au",
            f"T&C Received - {submission.partner_one} & {submission.partner_two}",
            admin_body
        )

        flash(
            'Terms submitted successfully.',
            'success'
        )

        return redirect(
            url_for('hub.terms_thank_you')
        )

    return render_template(
        'weddings/terms_and_conditions.html',
        today=date.today().isoformat()
    )

# ---------------------------------------------------------
# WEDDING INSPIRATIONS
# ---------------------------------------------------------


@hub_bp.route(
    '/inspirations/category/<int:category_id>/delete',
    methods=['POST']
)
@login_required
def inspiration_category_delete(category_id):

    category = (
        InspirationCategory.query
        .get_or_404(category_id)
    )

    if category.items:

        flash(
            'Category cannot be deleted because it contains inspiration items.',
            'warning'
        )

        return redirect(
            url_for(
                'hub.inspiration_categories_manage'
            )
        )

    db.session.delete(category)

    db.session.commit()

    flash(
        'Category deleted.',
        'success'
    )

    return redirect(
        url_for(
            'hub.inspiration_categories_manage'
        )
    )

@hub_bp.route(
    '/inspirations/categories',
    methods=['GET', 'POST']
)
@login_required
def inspiration_categories_manage():

    if request.method == 'POST':

        category = InspirationCategory(
            name=request.form['name'],
            description=request.form.get(
                'description'
            ),
            active=True
        )

        db.session.add(category)
        db.session.commit()

        flash(
            'Category created.',
            'success'
        )

        return redirect(
            url_for(
                'hub.inspiration_categories_manage'
            )
        )

    categories = (
        InspirationCategory.query
        .order_by(
            InspirationCategory.display_order,
            InspirationCategory.name
        )
        .all()
    )

    return render_template(
        'weddings/inspirations/categories.html',
        categories=categories
    )


@hub_bp.route(
    '/inspirations/item/<int:item_id>/delete',
    methods=['POST']
)
@login_required
def inspiration_delete(item_id):

    item = InspirationItem.query.get_or_404(
        item_id
    )

    db.session.delete(item)

    db.session.commit()

    flash(
        'Inspiration deleted.',
        'success'
    )

    return redirect(
        url_for(
            'hub.inspirations_admin'
        )
    )

@hub_bp.route(
    '/inspirations/new',
    methods=['GET', 'POST']
)
@login_required
def inspiration_new():

    categories = (
        InspirationCategory.query
        .filter_by(active=True)
        .order_by(
            InspirationCategory.display_order
        )
        .all()
    )

    selected_category = request.args.get(
        'category_id',
        type=int
    )

    if request.method == 'POST':

        item = InspirationItem(
            category_id=request.form['category_id'],
            title=request.form['title'],
            short_description=request.form.get(
                'short_description'
            ),
            price_from=request.form.get(
                'price_from'
            ) or None,
            featured='featured' in request.form,
            active='active' in request.form
        )

        db.session.add(item)
        db.session.commit()

        flash(
            'Inspiration created.',
            'success'
        )

        return redirect(
            url_for(
                'hub.inspiration_edit',
                item_id=item.id
            )
        )

    return render_template(
        'weddings/inspirations/new.html',
        categories=categories,
        selected_category=selected_category
    )

@hub_bp.route('/inspirations')
@login_required
def inspirations():

    categories = (
        InspirationCategory.query
        .filter_by(active=True)
        .order_by(
            InspirationCategory.display_order
        )
        .all()
    )

    return render_template(
        'weddings/inspirations/index.html',
        categories=categories
    )


@hub_bp.route('/inspirations/category/<int:category_id>')
@login_required
def inspiration_category(category_id):

    category = InspirationCategory.query.get_or_404(
        category_id
    )

    return render_template(
        'weddings/inspirations/category.html',
        category=category
    )

@hub_bp.route('/inspirations/item/<int:item_id>')
@login_required
def inspiration_item(item_id):

    item = InspirationItem.query.get_or_404(
        item_id
    )

    return render_template(
        'weddings/inspirations/item.html',
        item=item
    )

@hub_bp.route('/inspirations/admin')
@login_required
def inspirations_admin():

    categories = (
        InspirationCategory.query
        .order_by(
            InspirationCategory.display_order
        )
        .all()
    )

    return render_template(
        'weddings/inspirations/admin.html',
        categories=categories
    )

@hub_bp.route(
    '/inspirations/photo/<int:photo_id>/update',
    methods=['POST']
)
@login_required
def inspiration_photo_update(photo_id):

    photo = InspirationPhoto.query.get_or_404(
        photo_id
    )

    photo.caption = request.form.get(
        'caption'
    )

    photo.display_order = int(
        request.form.get(
            'display_order',
            0
        ) or 0
    )

    db.session.commit()

    flash(
        'Photo updated.',
        'success'
    )

    return redirect(
        url_for(
            'hub.inspiration_edit',
            item_id=photo.inspiration_id
        )
    )

@hub_bp.route(
    '/inspirations/item/<int:item_id>/edit',
    methods=['GET', 'POST']
)
@login_required
def inspiration_edit(item_id):

    item = InspirationItem.query.get_or_404(
        item_id
    )

    if request.method == 'POST':

        item.title = request.form['title']

        item.short_description = request.form.get(
            'short_description'
        )

        item.price_from = (
            request.form.get('price_from')
            or None
        )

        item.featured = (
            'featured' in request.form
        )

        item.active = (
            'active' in request.form
        )

        db.session.commit()

        flash(
            'Inspiration updated.',
            'success'
        )

        return redirect(
            url_for(
                'hub.inspiration_edit',
                item_id=item.id
            )
        )

    return render_template(
        'weddings/inspirations/edit_item.html',
        item=item
    )

@hub_bp.route(
    '/inspirations/item/<int:item_id>/upload',
    methods=['POST']
)
@login_required
def inspiration_upload(item_id):

    item = InspirationItem.query.get_or_404(item_id)

    file = request.files.get('photo')

    if not file:
        flash('No file selected', 'danger')
        return redirect(request.referrer)

    filename = secure_filename(file.filename)

    upload_folder = os.path.join(
        'static',
        'uploads',
        'inspirations'
    )

    os.makedirs(upload_folder, exist_ok=True)

    file.save(
        os.path.join(
            upload_folder,
            filename
        )
    )

    photo = InspirationPhoto(
        inspiration_id=item.id,
        filename=filename,
        caption=request.form.get('caption')
    )

    db.session.add(photo)
    db.session.commit()

    flash(
        'Photo uploaded successfully',
        'success'
    )

    return redirect(
        url_for(
            'hub.inspiration_edit',
            item_id=item.id
        )
    )

@hub_bp.route(
    '/inspirations/photo/<int:photo_id>/delete',
    methods=['POST']
)
@login_required
def inspiration_photo_delete(photo_id):

    photo = InspirationPhoto.query.get_or_404(
        photo_id
    )

    item_id = photo.inspiration_id

    db.session.delete(photo)
    db.session.commit()

    flash(
        'Photo deleted.',
        'success'
    )

    return redirect(
        url_for(
            'hub.inspiration_edit',
            item_id=item_id
        )
    )

@hub_bp.route('/inspirations/dashboard')
@login_required
def inspirations_dashboard():

    return render_template(
        'weddings/inspirations/dashboard.html'
    )

@hub_bp.route('/incoming-tc/<int:submission_id>')
@login_required
def incoming_tc_view(submission_id):

    submission = (
        WeddingTermsAcceptance.query
        .get_or_404(submission_id)
    )

    terms_template = (
        f"weddings/terms_versions/"
        f"{submission.terms_version}_legal.html"
    )
    return render_template(
        'weddings/incoming_tc_view.html',
        submission=submission,
        terms_template=terms_template
    )

@hub_bp.route(
    '/incoming-tc/<int:submission_id>/approve',
    methods=['POST']
)
@login_required
def approve_tc_submission(submission_id):

    submission = (
        WeddingTermsAcceptance.query
        .get_or_404(submission_id)
    )

    wedding = Wedding(

        bride_name=submission.partner_one,
        bride_mobile=submission.primary_mobile,
        bride_email=submission.primary_email,

        groom_name=submission.partner_two,
        groom_mobile=submission.secondary_mobile,
        groom_email=submission.secondary_email,

        client_email=submission.primary_email,
        client_phone=submission.primary_mobile,

        wedding_date=submission.event_date,
        start_time=submission.start_time,

        event_type=submission.event_type,
        service=submission.food_service,

        est_guests=str(
            submission.guest_count or ''
        ),

        other_information=submission.additional_info,

        submission_date=submission.created_at,

        booking_status='approved',

        tnc_version=submission.terms_version,

        price_version=submission.price_version
    )

    db.session.add(wedding)

    db.session.flush()

    planning = WeddingPlanningForm(
        wedding_id=wedding.id,
        guest_adults=submission.guest_count or 0,
        planning_status='Draft'
    )

    db.session.add(planning)

    submission.status = 'approved'

    submission.approved_wedding_id = (
        wedding.id
    )

    db.session.commit()

    flash(
        'Wedding approved and created.',
        'success'
    )

    return redirect(
        url_for('hub.incoming_tc')
    )

@hub_bp.route('/terms-and-conditions/thank-you')
def terms_thank_you():

    return render_template(
        'weddings/terms_thank_you.html'
    )

@hub_bp.route(
    '/admin/rehearsals/add',
    methods=['GET', 'POST']
)
@login_required
def rehearsal_add():

    if current_user.role not in [
        'admin',
        'management'
    ]:
        abort(403)

    if request.method == 'POST':

        rehearsal = Appointment(

            name=request.form['name'],

            email='rehearsal@cherbonwaters.com',

            phone=request.form.get(
                'phone',
                ''
            ),

            day=datetime.strptime(
                request.form['day'],
                '%Y-%m-%d'
            ).date(),

            time_label=request.form['time'],

            appointment_type='rehearsal',

            status='booked',

            staff_notes=request.form.get(
                'staff_notes',
                ''
            )
        )

        db.session.add(rehearsal)
        db.session.commit()

        flash(
            'Rehearsal added successfully.',
            'success'
        )

        return redirect(
            url_for('hub.appointments_admin')
        )

    return render_template(
        'weddings/rehearsal_add.html'
    )


@hub_bp.route(
    '/admin/rehearsals/<int:appt_id>/complete',
    methods=['POST']
)
@login_required
def rehearsal_complete(appt_id):

    if current_user.role not in [
        'admin',
        'management'
    ]:
        abort(403)

    appt = Appointment.query.get_or_404(
        appt_id
    )

    appt.status = 'closed'

    db.session.commit()

    flash(
        'Rehearsal completed.',
        'success'
    )

    return redirect(
        url_for('hub.appointments_admin')
    )