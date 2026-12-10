import json
import logging
import uuid
from pathlib import Path
from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import get_db
from app.models.classification_feedback import ClassificationFeedback, FeedbackReviewStatus
from app.models.user import User, UserRole
from app.models.waste_report import WasteReport
from app.schemas.pagination import PaginatedResponse
from app.schemas.waste_report import (
    WasteIdentificationResponse,
    WasteReportResponse,
    DeleteReportResponse,
    KnowledgeBaseSearchResponse,
    TaxonomyResponse,
    FeedbackCreateRequest,
    FeedbackResponse,
)
from app.services.waste_classifier import (
    BaseWasteClassifier,
    ClassifierUnavailableError,
    get_waste_classifier,
    get_taxonomy,
    get_fine_class_info,
    CorruptedImageError,
    InvalidImageError,
)
from app.services.disposal_guidance import get_disposal_guidance
from app.services.knowledge_base import search_knowledge_base, enrich_with_knowledge_base
from app.services.storage import BaseStorageService, get_storage_service
from app.utils.dependencies import get_current_user

logger = logging.getLogger("app.routers.waste")
settings = get_settings()

router = APIRouter(prefix="/waste", tags=["Waste Identification & Reports"])

MAGIC_SIGNATURES = {
    "jpeg": b"\xff\xd8\xff",
    "png": b"\x89PNG\r\n\x1a\n",
    "webp": (b"RIFF", b"WEBP"),
}


def validate_image_bytes(content: bytes) -> bool:
    if len(content) < 12:
        return False
    if content.startswith(MAGIC_SIGNATURES["jpeg"]):
        return True
    if content.startswith(MAGIC_SIGNATURES["png"]):
        return True
    if content.startswith(MAGIC_SIGNATURES["webp"][0]) and content[8:12] == MAGIC_SIGNATURES["webp"][1]:
        return True
    return False


@router.post(
    "/identify",
    response_model=WasteIdentificationResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload image, identify waste, and receive disposal guidance",
    description="Validates uploaded image, runs active vision provider (local offline MobileCLIP2-S0 by default), maps against EcoCycle taxonomy & 333-item knowledge base, enforces hazard warnings, and persists report.",
)
async def identify_waste(
    file: UploadFile = File(..., description="Waste image file (JPG, PNG, WEBP, max 5MB)"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    classifier: BaseWasteClassifier = Depends(get_waste_classifier),
    storage: BaseStorageService = Depends(get_storage_service),
):
    original_filename = file.filename or ""
    file_ext = Path(original_filename).suffix.lower()

    if file_ext not in settings.ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported file extension '{file_ext}'. Allowed formats: "
                f"{', '.join(settings.ALLOWED_IMAGE_EXTENSIONS)}"
            ),
        )

    if file.content_type not in settings.ALLOWED_IMAGE_MIME_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported MIME type '{file.content_type}'. Allowed types: "
                f"{', '.join(settings.ALLOWED_IMAGE_MIME_TYPES)}"
            ),
        )

    max_size_bytes = settings.max_upload_bytes
    content = await file.read()

    if len(content) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="The uploaded file is empty.",
        )

    if len(content) > max_size_bytes:
        limit_mb = round(max_size_bytes / (1024 * 1024), 1)
        raise HTTPException(
            status_code=413,
            detail=(
                f"File size exceeds the limit of {limit_mb} MB. "
                f"Uploaded: {round(len(content) / (1024 * 1024), 2)} MB."
            ),
        )

    if not validate_image_bytes(content):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file content does not match a valid image format (JPEG, PNG, or WEBP).",
        )

    unique_filename = f"{uuid.uuid4().hex}{file_ext}"

    try:
        relative_image_path = await storage.save_image(content, unique_filename)
    except Exception:
        logger.exception("Failed to write image to storage")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to store uploaded image. Please try again later.",
        )

    save_path = settings.upload_path / unique_filename
    try:
        classification = classifier.classify(
            image_input=save_path if save_path.exists() else content,
            original_filename=original_filename,
        )
    except (CorruptedImageError, InvalidImageError) as img_exc:
        await storage.delete_image(relative_image_path)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(img_exc),
        )
    except ClassifierUnavailableError as unavail_exc:
        await storage.delete_image(relative_image_path)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(unavail_exc),
        )
    except Exception:
        logger.exception("Classification service error")
        await storage.delete_image(relative_image_path)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Waste classification service encountered an internal error.",
        )

    waste_type = classification.get("waste_type", "Other")
    confidence = classification.get("confidence", None)
    is_low_confidence = bool(classification.get("is_low_confidence", False))
    message = classification.get("message")
    model_used = classification.get("model_used")
    model_version = classification.get("model_version")
    provider = classification.get("provider")
    decision_status = classification.get("decision_status")
    confidence_label = classification.get("confidence_label")
    object_name = classification.get("object_name")
    material = classification.get("material")
    visible_condition = classification.get("visible_condition")
    multiple_objects = bool(classification.get("multiple_objects", False))
    detected_objects = classification.get("detected_objects", []) or []
    detected_categories = classification.get("detected_categories")
    reasoning = classification.get("reasoning")
    subtype = classification.get("subtype")
    fine_class = classification.get("fine_class")
    india_bin = classification.get("india_bin")
    top_3 = classification.get("top_3_predictions", [])
    hazard_warning = classification.get("hazard_warning")

    guidance = get_disposal_guidance(
        waste_type,
        is_low_confidence=is_low_confidence,
        subtype=subtype,
        fine_class=None if is_low_confidence else fine_class,
    )
    kb_match = enrich_with_knowledge_base(
        fine_class,
        waste_type,
        db=db,
        object_name=object_name,
    )

    if kb_match and not is_low_confidence:
        if kb_match.get("do_steps"):
            guidance["do"] = kb_match["do_steps"]
            guidance["action_steps"] = kb_match["do_steps"]
        if kb_match.get("dont_steps"):
            guidance["dont"] = kb_match["dont_steps"]
            guidance["precautions"] = kb_match["dont_steps"]
        if kb_match.get("environmental_impact"):
            guidance["environmental_impact"] = kb_match["environmental_impact"]

    waste_report = WasteReport(
        user_id=current_user.id,
        image_path=relative_image_path,
        waste_type=waste_type,
        fine_class=fine_class,
        india_bin=india_bin or guidance.get("india_bin"),
        confidence=confidence,
        is_low_confidence=is_low_confidence,
        model_version=model_version,
        disposal_guidance=json.dumps(guidance),
        description=message if is_low_confidence else object_name,
    )

    try:
        db.add(waste_report)
        db.commit()
        db.refresh(waste_report)
    except Exception:
        db.rollback()
        logger.exception("Database transaction failed while saving waste report")
        await storage.delete_image(relative_image_path)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database transaction failed while saving waste report.",
        )

    logger.info(
        "Waste identified for user %s: type=%s fine=%s conf=%s report_id=%s",
        current_user.id,
        waste_report.waste_type,
        waste_report.fine_class,
        waste_report.confidence,
        waste_report.id,
    )

    return {
        "id": waste_report.id,
        "waste_type": waste_report.waste_type,
        "confidence": waste_report.confidence,
        "provider": provider,
        "decision_status": decision_status,
        "confidence_label": confidence_label,
        "object_name": object_name,
        "material": material,
        "visible_condition": visible_condition,
        "multiple_objects": multiple_objects,
        "detected_objects": detected_objects,
        "detected_categories": detected_categories,
        "reasoning": reasoning,
        "image_path": waste_report.image_path,
        "category": guidance.get("category"),
        "recommended_bin": guidance.get("recommended_bin"),
        "india_bin": waste_report.india_bin,
        "fine_class": waste_report.fine_class,
        "subtype": guidance.get("subtype"),
        "guidance": guidance,
        "recommendation": guidance,
        "created_at": waste_report.created_at,
        "is_low_confidence": is_low_confidence,
        "message": message,
        "model_used": model_used,
        "model_version": model_version,
        "top_3_predictions": top_3,
        "hazard_warning": hazard_warning,
        "kb_match": kb_match,
    }


@router.get(
    "/search",
    response_model=KnowledgeBaseSearchResponse,
    summary="Search disposal knowledge base by item name",
    description="Searches 330+ common household and street waste items by name, alias, or material without needing a photo.",
)
def search_waste_items(
    q: str = Query("", max_length=120, description="Search query e.g. 'pizza box', 'CFL bulb'"),
    limit: int = Query(12, ge=1, le=50),
    db: Session = Depends(get_db),
):
    items = search_knowledge_base(q, limit=limit, db=db)
    return {
        "query": q,
        "count": len(items),
        "items": items,
    }


@router.get(
    "/taxonomy",
    response_model=TaxonomyResponse,
    summary="Get canonical waste taxonomy and India BBMP bins",
)
def get_waste_taxonomy():
    return get_taxonomy()


@router.post(
    "/reports/{report_id}/feedback",
    response_model=FeedbackResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Submit classification correction feedback",
    description="Allows the report owner or an admin to mark a classification as wrong and provide the corrected fine class.",
)
def submit_report_feedback(
    report_id: int,
    payload: FeedbackCreateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    report = db.query(WasteReport).filter(WasteReport.id == report_id).first()
    if not report:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Waste report not found.")

    if report.user_id != current_user.id and current_user.role != UserRole.ADMIN.value:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You can only submit feedback for your own waste reports.",
        )

    fine_info = get_fine_class_info(payload.corrected_fine_class)
    if not fine_info:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Unknown fine_class '{payload.corrected_fine_class}'. Check /api/waste/taxonomy.",
        )

    fb = ClassificationFeedback(
        waste_report_id=report.id,
        user_id=current_user.id,
        predicted_fine_class=report.fine_class,
        predicted_category=report.waste_type,
        corrected_fine_class=fine_info["fine_class"],
        corrected_category=fine_info["top_level_category"],
        notes=payload.notes.strip() if payload.notes else None,
        review_status=FeedbackReviewStatus.PENDING.value,
    )
    db.add(fb)
    db.commit()
    db.refresh(fb)
    return fb


@router.get(
    "/reports",
    response_model=PaginatedResponse[WasteReportResponse],
    summary="Get user waste report history",
)
def get_waste_reports(
    page: int = Query(1, ge=1, description="Page number (1-indexed)"),
    limit: int = Query(10, ge=1, le=100, description="Items per page (max 100)"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    query = db.query(WasteReport)
    if current_user.role != UserRole.ADMIN.value:
        query = query.filter(WasteReport.user_id == current_user.id)

    total = query.count()
    offset = (page - 1) * limit
    items = query.order_by(WasteReport.created_at.desc()).offset(offset).limit(limit).all()
    return PaginatedResponse.create(items=items, page=page, limit=limit, total=total)


@router.get(
    "/reports/{report_id}",
    response_model=WasteReportResponse,
    summary="Get an individual waste report by ID",
)
def get_waste_report_by_id(
    report_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if report_id <= 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Waste report ID must be a positive integer.",
        )

    report = db.query(WasteReport).filter(WasteReport.id == report_id).first()
    if not report:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Waste report not found.",
        )

    if report.user_id != current_user.id and current_user.role != UserRole.ADMIN.value:
        logger.warning(
            "Unauthorized report access attempt: user %s tried to read report %s",
            current_user.id,
            report_id,
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to access this waste report.",
        )

    return report


@router.delete(
    "/reports/{report_id}",
    response_model=DeleteReportResponse,
    summary="Delete a waste report",
)
async def delete_waste_report(
    report_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    storage: BaseStorageService = Depends(get_storage_service),
):
    if report_id <= 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Waste report ID must be a positive integer.",
        )

    report = db.query(WasteReport).filter(WasteReport.id == report_id).first()
    if not report:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Waste report not found.",
        )

    if report.user_id != current_user.id and current_user.role != UserRole.ADMIN.value:
        logger.warning(
            "Unauthorized delete attempt: user %s tried to delete report %s",
            current_user.id,
            report_id,
        )
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You do not have permission to delete this waste report.",
        )

    if report.image_path:
        await storage.delete_image(report.image_path)

    db.delete(report)
    db.commit()

    return {
        "message": "Waste report deleted successfully.",
        "id": report_id,
    }
