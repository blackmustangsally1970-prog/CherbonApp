from datetime import datetime

from extensions import db


class WeddingTermsAcceptance(db.Model):

    __tablename__ = 'wedding_terms_acceptance'

    id = db.Column(
        db.Integer,
        primary_key=True
    )

    created_at = db.Column(
        db.DateTime,
        default=datetime.utcnow
    )

    event_date = db.Column(
        db.Date
    )

    partner_one = db.Column(
        db.String(200)
    )

    partner_two = db.Column(
        db.String(200)
    )

    primary_email = db.Column(
        db.String(255)
    )

    secondary_email = db.Column(
        db.String(255)
    )

    primary_mobile = db.Column(
        db.String(50)
    )

    secondary_mobile = db.Column(
        db.String(50)
    )

    event_type = db.Column(
        db.String(100)
    )

    food_service = db.Column(
        db.String(100)
    )

    guest_count = db.Column(
        db.Integer
    )

    start_time = db.Column(
        db.String(20)
    )

    additional_info = db.Column(
        db.Text
    )

    agree_terms = db.Column(
        db.Boolean,
        default=False
    )

    authority_confirm = db.Column(
        db.Boolean,
        default=False
    )

    acceptance_date = db.Column(
        db.Date
    )

    full_name = db.Column(
        db.String(200)
    )

    signature_data = db.Column(
        db.Text
    )

    status = db.Column(
        db.String(50),
        default='pending'
    )

    appointment_id = db.Column(
        db.Integer,
        db.ForeignKey('appointments.id')
    )

    terms_version = db.Column(
        db.String(50)
    )

    approved_wedding_id = db.Column(
        db.Integer
    )

    price_version = db.Column(
        db.String(50)
    )


    photography_package = db.Column(
        db.Boolean,
        default=False
    )

    celebrant_package = db.Column(
        db.Boolean,
        default=False
    )

    limousine_package = db.Column(
        db.Boolean,
        default=False
    )