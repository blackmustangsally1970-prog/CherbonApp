from datetime import datetime
from extensions import db

class WeddingTimelineEvent(db.Model):
    __tablename__ = 'wedding_timeline_events'

    id = db.Column(db.Integer, primary_key=True)

    wedding_id = db.Column(
        db.Integer,
        db.ForeignKey('wedding.id'),
        nullable=False
    )

    display_order = db.Column(db.Integer)

    event_name = db.Column(
        db.String(200),
        nullable=False
    )

    event_time = db.Column(db.Time)

    event_date = db.Column(db.Date)

    notes = db.Column(db.Text)

    wedding = db.relationship(
        'Wedding',
        backref='timeline_events'
    )