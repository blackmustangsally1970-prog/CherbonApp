# equestrian/routes.py

from flask import Blueprint, render_template
from datetime import datetime
from zoneinfo import ZoneInfo

from .services import build_lessons_context
from extensions import db
from models import Time, LessonTimeMaster

equestrian_bp = Blueprint(
    "equestrian",
    __name__
)


@equestrian_bp.route("/lessons_by_date_v2")
def lessons_by_date_v2():

    from flask import request

    date_str = request.args.get("date")

    if date_str:
        try:
            selected_date = datetime.strptime(
                date_str, "%Y-%m-%d"
            ).date()
        except ValueError:
            selected_date = datetime.now(
                ZoneInfo("Australia/Brisbane")
            ).date()
    else:
        selected_date = datetime.now(
            ZoneInfo("Australia/Brisbane")
        ).date()

    selected_date_str = selected_date.strftime("%Y-%m-%d")

    ctx = build_lessons_context(
        selected_date,
        selected_date_str
    )

    return render_template(
        "equestrian/lessons_by_date_v2.html",
        selected_date=selected_date_str,
        **ctx
    )

@equestrian_bp.route("/lesson_time_master")
def lesson_time_master():

    times = (
        db.session.query(Time)
        .order_by(Time.timerange)
        .all()
    )

    selected_rows = (
        db.session.query(LessonTimeMaster)
        .all()
    )

    selected = {
        (row.time_id, row.weekday)
        for row in selected_rows
    }

    return render_template(
        "equestrian/lesson_time_master.html",
        times=times,
        selected=selected
    )

