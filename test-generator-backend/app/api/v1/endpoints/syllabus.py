"""Syllabus API endpoints serving the canonical CBSE 2026-27 Mathematics curriculum."""
from typing import Optional
from fastapi import APIRouter, HTTPException, Query, Response

from app.services import maths_syllabus

router = APIRouter(tags=["Syllabus"])


@router.get("/syllabus/maths")
async def get_maths_syllabus(
    response: Response,
    class_param: Optional[str] = Query(default=None, alias="class"),
    class_grade: Optional[str] = Query(default=None),
    course: Optional[str] = Query(default=None, max_length=30),
    include_formative: bool = Query(default=False),
    include_out_of_syllabus: bool = Query(default=False),
):
    """Return canonical CBSE 2026-27 Maths syllabus structured by class -> unit -> chapter -> topic/subtopic.

    Supports both ``?class=10`` and ``?class_grade=10`` query parameters.
    ``include_formative`` defaults to False (Class XI Page 6 formative-only topics omitted).
    ``include_out_of_syllabus`` defaults to False (deleted NCERT topics omitted).
    """
    target_class = class_grade or class_param
    try:
        payload = maths_syllabus.get_syllabus_payload(
            class_grade=target_class,
            course=course,
            include_formative=include_formative,
            include_out_of_syllabus=include_out_of_syllabus,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    response.headers["Cache-Control"] = "public, max-age=300"
    return payload
