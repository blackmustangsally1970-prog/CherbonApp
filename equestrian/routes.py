# equestrian/routes.py

from flask import Blueprint, render_template, request, flash, redirect, url_for
from datetime import datetime
from zoneinfo import ZoneInfo

from flask_wtf.csrf import generate_csrf, validate_csrf
from wtforms.validators import ValidationError
from flask import abort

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

@equestrian_bp.route("/lesson_time_master", methods=["GET", "POST"])
def lesson_time_master():

    times = (
        db.session.query(Time)
        .order_by(Time.timerange)
        .all()
    )

    if request.method == "POST":

        try:
            validate_csrf(
                request.form.get("csrf_token", "")
            )
        except ValidationError:
            abort(400, description="Invalid or expired form token")

        valid_ids = {t.time_id for t in times}

        selected_pairs = set()

        for value in request.form.getlist("selected_times"):

            try:
                time_id, weekday = map(int, value.split("_"))
            except (ValueError, TypeError):
                return "Invalid timetable selection", 400

            if time_id not in valid_ids or weekday not in range(7):
                return "Invalid timetable selection", 400

            selected_pairs.add((time_id, weekday))

        try:
            # Replace the weekly selections as one transaction.
            db.session.query(LessonTimeMaster).delete()

            for time_id, weekday in sorted(selected_pairs):

                db.session.add(
                    LessonTimeMaster(
                        time_id=time_id,
                        weekday=weekday
                    )
                )

            db.session.commit()

        except Exception:
            db.session.rollback()
            raise

        flash("Weekly lesson timetable saved successfully.", "success")

        return redirect(
            url_for("equestrian.lesson_time_master")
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
        selected=selected,
        csrf_token_value=generate_csrf()
    )

