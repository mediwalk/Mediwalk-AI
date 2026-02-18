import os
import json
from typing import List, Optional, Literal, Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from google import genai

app = FastAPI(title="MediWalk AI (Gemini Echo)")

# ====== 1) Request 스키마 (RouteGenerationRequest) ======
ActivityLevel = Literal["MODERATE", "ACTIVE", "MAXIMUM"]
SlopeLevel = Literal["GENTLE", "MODERATE", "STEEP"]

class RouteFilterRequest(BaseModel):
    activityLevel: Optional[ActivityLevel] = None
    slopeLevel: Optional[SlopeLevel] = None
    includeRestPoints: Optional[bool] = None
    natureFriendly: Optional[bool] = None
    pedestrianOnly: Optional[bool] = None

class RouteGenerationRequest(BaseModel):
    userId: int
    currentLatitude: float
    currentLongitude: float
    destinationIds: List[int]
    filter: Optional[RouteFilterRequest] = None


# ====== 2) Gemini Client ======
def get_gemini_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY env var is not set")
    return genai.Client(api_key=api_key)


# ====== 3) 안전한 JSON 파싱 ======
def safe_json_loads(text: str) -> Optional[Any]:
    try:
        return json.loads(text)
    except Exception:
        return None


# ====== 4) 엔드포인트 ======

@app.post("/echo", response_model=RouteGenerationRequest)
def echo_local(req: RouteGenerationRequest):
    """
    ✅ 100% 정확한 에코(서버가 그대로 반환)
    Gemini 없이도 백엔드 연동 테스트 가능.
    """
    return req


@app.post("/gemini/echo")
def gemini_echo(req: RouteGenerationRequest):
    """
    ✅ Gemini에도 전달해서 '동일 JSON 반환'을 시도.
    - Gemini 결과가 원본과 동일하면 Gemini 결과 반환
    - 다르면 원본(req) 반환 + gemini_raw 포함 (디버깅용)
    """
    client = get_gemini_client()

    # 원본 JSON(타입/값)을 딱 고정하기 위해 dict로 만들고 문자열로 전달
    original = req.model_dump()

    prompt = (
        "You are a JSON echo service.\n"
        "Return EXACTLY the same JSON you receive.\n"
        "Rules:\n"
        "- Return only JSON.\n"
        "- Do not add/remove fields.\n"
        "- Keep values and types unchanged.\n\n"
        f"JSON:\n{json.dumps(original, ensure_ascii=False)}"
    )

    try:
        resp = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt
        )
        gemini_text = (resp.text or "").strip()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gemini call failed: {e}")

    parsed = safe_json_loads(gemini_text)

    # Gemini가 JSON만 잘 반환했는지 확인
    if parsed is None:
        return {
            "returned": original,          # 원본 반환(안전)
            "gemini_ok": False,
            "reason": "Gemini did not return valid JSON only.",
            "gemini_raw": gemini_text,
        }

    # 완전 동일성 체크(키/값/타입)
    if parsed == original:
        return {
            "returned": parsed,
            "gemini_ok": True,
        }

    # 동일하지 않으면 원본을 반환(백엔드 연동 안정성 확보)
    return {
        "returned": original,
        "gemini_ok": False,
        "reason": "Gemini JSON differed from original. Returned original for safety.",
        "gemini_raw": gemini_text,
        "gemini_parsed": parsed,
    }
