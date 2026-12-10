import json
from datetime import datetime
from typing import Optional, List, Any, Dict
from pydantic import BaseModel, Field, model_validator


class TopPredictionItem(BaseModel):
    fine_class: str
    display_name: str
    waste_type: str
    india_bin: Optional[str] = None
    confidence: Optional[float] = None


class HazardWarning(BaseModel):
    triggered: bool = False
    severity: str = "high"
    matched_classes: List[str] = Field(default_factory=list)
    message: str = ""


class KnowledgeBaseMatch(BaseModel):
    slug: str
    item_name: str
    india_notes: Optional[str] = None
    aliases: List[str] = Field(default_factory=list)
    india_bin: Optional[str] = None
    do_steps: List[str] = Field(default_factory=list)
    dont_steps: List[str] = Field(default_factory=list)
    environmental_impact: Optional[str] = None


class KnowledgeBaseItemResponse(BaseModel):
    id: Optional[int] = None
    slug: str
    item_name: str
    aliases: List[str] = Field(default_factory=list)
    fine_class: str
    waste_type: str
    category: str
    india_bin: str
    recommended_bin: str
    subtype: Optional[str] = None
    do_steps: List[str] = Field(default_factory=list)
    dont_steps: List[str] = Field(default_factory=list)
    recyclable: bool = True
    is_hazardous: bool = False
    india_notes: Optional[str] = None
    environmental_impact: Optional[str] = None


class KnowledgeBaseSearchResponse(BaseModel):
    query: str
    count: int
    items: List[KnowledgeBaseItemResponse] = Field(default_factory=list)


class TaxonomyClassItem(BaseModel):
    fine_class: str
    display_name: str
    waste_type: str
    india_bin: str
    subtype: Optional[str] = None
    is_hazardous: bool = False
    is_ewaste: bool = False
    is_recyclable: bool = False


class TaxonomyResponse(BaseModel):
    top_level_categories: List[str]
    bins: List[str]
    classes: List[TaxonomyClassItem]


class DisposalGuidanceResponse(BaseModel):
    category: Optional[str] = Field(None, example="Recyclable Waste")
    subtype: Optional[str] = Field(None, example="PET Plastic (#1)")
    fine_class: Optional[str] = None
    india_bin: Optional[str] = None
    recommended_bin: Optional[str] = Field(None, example="Dry Waste / Plastic Recycling")
    bin: Optional[str] = Field(None, example="Dry Waste / Plastic Recycling")
    primary_method: Optional[str] = None
    recycling_methods: List[str] = Field(default_factory=list)
    disposal_method: str = ""
    recommendation: Optional[str] = None
    do: List[str] = Field(default_factory=list)
    action_steps: Optional[List[str]] = None
    dont: List[str] = Field(default_factory=list)
    precautions: Optional[List[str]] = None
    environmental_impact: Optional[str] = None
    recyclable: bool = True
    collection_recommended: bool = False


class WasteReportBase(BaseModel):
    image_path: Optional[str] = Field(None, example="/uploads/sample-bottle.jpg")
    waste_type: Optional[str] = Field(None, example="Plastic")
    confidence: Optional[float] = Field(None, ge=0.0, le=1.0, example=0.94)
    description: Optional[str] = Field(None, example="Clear plastic bottle.")


class WasteReportCreate(WasteReportBase):
    user_id: int = Field(..., example=1)


class WasteIdentificationResponse(BaseModel):
    id: int
    waste_type: str
    confidence: Optional[float] = None
    provider: Optional[str] = None
    decision_status: Optional[str] = None
    confidence_label: Optional[str] = None
    object_name: Optional[str] = None
    material: Optional[str] = None
    visible_condition: Optional[str] = None
    multiple_objects: bool = False
    detected_objects: List[str] = Field(default_factory=list)
    detected_categories: Optional[List[Dict[str, Any]]] = None
    reasoning: Optional[str] = None
    image_path: str
    category: Optional[str] = None
    recommended_bin: Optional[str] = None
    india_bin: Optional[str] = None
    fine_class: Optional[str] = None
    subtype: Optional[str] = None
    guidance: Optional[DisposalGuidanceResponse] = None
    recommendation: Optional[DisposalGuidanceResponse] = None
    created_at: datetime
    is_low_confidence: Optional[bool] = False
    message: Optional[str] = None
    model_used: Optional[str] = None
    model_version: Optional[str] = None
    top_3_predictions: List[TopPredictionItem] = Field(default_factory=list)
    hazard_warning: Optional[HazardWarning] = None
    kb_match: Optional[KnowledgeBaseMatch] = None

    class Config:
        from_attributes = True


class WasteReportResponse(BaseModel):
    id: int
    user_id: int
    waste_type: Optional[str] = None
    fine_class: Optional[str] = None
    india_bin: Optional[str] = None
    confidence: Optional[float] = None
    is_low_confidence: bool = False
    model_version: Optional[str] = None
    image_path: Optional[str] = None
    description: Optional[str] = None
    guidance: Optional[DisposalGuidanceResponse] = None
    created_at: datetime

    class Config:
        from_attributes = True

    @model_validator(mode="before")
    @classmethod
    def parse_guidance_field(cls, data: Any) -> Any:
        if hasattr(data, "disposal_guidance"):
            raw_guidance = getattr(data, "disposal_guidance", None)
            guidance_dict = None
            if raw_guidance and isinstance(raw_guidance, str):
                try:
                    parsed = json.loads(raw_guidance)
                    if isinstance(parsed, dict) and "disposal_method" in parsed:
                        guidance_dict = parsed
                except Exception:
                    guidance_dict = None
            return {
                "id": data.id,
                "user_id": data.user_id,
                "waste_type": data.waste_type,
                "fine_class": getattr(data, "fine_class", None),
                "india_bin": getattr(data, "india_bin", None),
                "confidence": data.confidence,
                "is_low_confidence": bool(getattr(data, "is_low_confidence", False)),
                "model_version": getattr(data, "model_version", None),
                "image_path": data.image_path,
                "description": data.description,
                "guidance": guidance_dict,
                "created_at": data.created_at,
            }
        elif isinstance(data, dict) and "disposal_guidance" in data:
            raw_guidance = data.get("disposal_guidance")
            if raw_guidance and isinstance(raw_guidance, str):
                try:
                    parsed = json.loads(raw_guidance)
                    if isinstance(parsed, dict) and "disposal_method" in parsed:
                        data["guidance"] = parsed
                    else:
                        data["guidance"] = None
                except Exception:
                    data["guidance"] = None
        return data


class FeedbackCreateRequest(BaseModel):
    corrected_fine_class: str = Field(..., min_length=2, max_length=64)
    notes: Optional[str] = Field(None, max_length=500)


class FeedbackResponse(BaseModel):
    id: int
    waste_report_id: int
    user_id: int
    predicted_fine_class: Optional[str] = None
    predicted_category: Optional[str] = None
    corrected_fine_class: str
    corrected_category: str
    notes: Optional[str] = None
    review_status: str
    reviewed_by_admin: Optional[int] = None
    reviewed_at: Optional[datetime] = None
    created_at: datetime

    class Config:
        from_attributes = True


class DeleteReportResponse(BaseModel):
    message: str = Field(..., example="Waste report deleted successfully.")
    id: int = Field(..., example=1)
