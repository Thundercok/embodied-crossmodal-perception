"""
FastAPI Multimodal Scene Narration Gateway (Dev 1 Cloud Fallback).

Handles strictly opt-in, transient scene queries ("Trước mặt tôi có gì?") when on-device
YOLO + ML Kit primitives need higher-level semantic synthesis in concise Vietnamese.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

from ecp.profiles import ImpairmentProfile, MobilityState


@dataclass(frozen=True)
class SceneQueryRequest:
    question_vi: str
    profile: ImpairmentProfile
    mobility: MobilityState
    user_consented_frame_upload: bool
    detected_objects: List[str]
    ocr_snippets: List[str]


@dataclass(frozen=True)
class SceneQueryResponse:
    answer_vi: str
    max_words: int
    used_remote_vlm: bool


def build_vietnamese_system_prompt(profile: ImpairmentProfile, mobility: MobilityState) -> str:
    """
    Constructs a concise, safety-first Vietnamese VLM prompt adapted to the user's
    mobility state so audio narration never blocks hazard awareness while walking.
    """
    word_budget = 18 if mobility == MobilityState.WALKING else 40
    return (
        "Bạn là trợ lý thị giác đeo trước ngực cho người khuyết tật tại Việt Nam. "
        f"Trả lời bằng tiếng Việt tự nhiên, tối đa {word_budget} từ, ưu tiên theo thứ tự: "
        "(1) nguy cơ va chạm/bậc thang kèm hướng giờ đồng hồ và khoảng cách ước lượng, "
        "(2) biển hiệu hoặc nội dung chữ quan trọng, (3) bối cảnh xung quanh. "
        f"Hồ sơ người dùng: {profile.value}. Không suy đoán thông tin không nhìn thấy rõ."
    )


def validate_scene_request(req: SceneQueryRequest) -> Optional[str]:
    """
    Enforces explicit user consent before transmitting any camera frame off-device.
    Checks run in the same order as `scene_request_error` (empty question first), so
    both functions report the same problem for the same request.
    """
    if not req.question_vi.strip():
        return "Câu hỏi trống."
    if not req.user_consented_frame_upload:
        return "Từ chối gửi ảnh lên máy chủ: chưa có xác nhận đồng ý lưu/truyền hình ảnh từ người dùng."
    return None


def scene_request_error(req: SceneQueryRequest) -> Optional[Tuple[int, str]]:
    """
    Maps a request problem to an HTTP status: 422 for a malformed request (empty
    question), 403 for a missing frame-upload consent. None when the request is valid.
    """
    err = validate_scene_request(req)
    if err is None:
        return None
    return (422, err) if not req.question_vi.strip() else (403, err)


def create_fastapi_app():
    """Lazy FastAPI factory so core unit tests run without requiring web server dependencies."""
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field, StrictBool

    app = FastAPI(title="Embodied Cross-Modal Perception — Scene API", version="0.1.0")

    class ScenePayload(BaseModel):
        question_vi: str = Field(..., examples=["Trước mặt tôi có gì?"])
        profile: ImpairmentProfile = ImpairmentProfile.BLIND
        mobility: MobilityState = MobilityState.STATIONARY
        # Explicit opt-in: only a JSON true counts (no "yes"/"1"/1 coercion).
        user_consented_frame_upload: StrictBool = False
        detected_objects: List[str] = Field(default_factory=list)
        ocr_snippets: List[str] = Field(default_factory=list)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "service": "embodied-crossmodal-perception"}

    @app.post("/v1/scene/prompt-preview")
    def prompt_preview(payload: ScenePayload) -> dict:
        req = SceneQueryRequest(
            question_vi=payload.question_vi,
            profile=payload.profile,
            mobility=payload.mobility,
            user_consented_frame_upload=payload.user_consented_frame_upload,
            detected_objects=payload.detected_objects,
            ocr_snippets=payload.ocr_snippets,
        )
        problem = scene_request_error(req)
        if problem is not None:
            raise HTTPException(status_code=problem[0], detail=problem[1])
        return {
            "system_prompt_vi": build_vietnamese_system_prompt(req.profile, req.mobility),
            "on_device_Anchors": {
                "objects": req.detected_objects,
                "ocr": req.ocr_snippets,
            },
        }

    return app
