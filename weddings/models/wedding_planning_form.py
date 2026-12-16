from datetime import datetime
from extensions import db

class WeddingPlanningForm(db.Model):
    __tablename__ = 'wedding_planning_forms'

    id = db.Column(db.Integer, primary_key=True)

    wedding_id = db.Column(
        db.Integer,
        db.ForeignKey('wedding.id'),
        nullable=False,
        unique=True
    )

    guest_adults = db.Column(db.Integer)
    guest_children = db.Column(db.Integer)
    vendor_meals = db.Column(db.Integer)

    ceremony_location = db.Column(db.String(100))
    ceremony_notes = db.Column(db.Text)

    ceremony_at_cherbon = db.Column(
        db.Boolean,
        default=True
    )

    americana_extra_chairs = db.Column(
        db.Integer,
        default=0
    )

    sound_system_required = db.Column(
        db.Boolean,
        default=False
    )

    registry_table_required = db.Column(
        db.Boolean,
        default=True
    )

    ceremony_chair_type = db.Column(
        db.String(20),
        default='Americana'
    )

    tiffany_chair_count = db.Column(
        db.Integer,
        default=0
    )

    fresh_petal_confetti = db.Column(
        db.Boolean,
        default=False
    )
    
    reception_style = db.Column(db.String(100))
    reception_notes = db.Column(db.Text)

    dietary_requirements = db.Column(db.Text)

    additional_information = db.Column(db.Text)

    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(
        db.DateTime,
        default=datetime.utcnow,
        onupdate=datetime.utcnow
    )

    wedding = db.relationship(
        'Wedding',
        backref=db.backref(
            'planning_form',
            uselist=False
        )
    )

    planning_status = db.Column(
        db.String(20),
        default='Draft'
    )