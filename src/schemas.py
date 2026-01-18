from pydantic import BaseModel, Field, field_validator

class PredictionRequest(BaseModel):
    text: str = Field(..., description="O texto para classificar", example="Ganhe dinheiro fácil agora")

    @field_validator('text')
    def text_must_not_be_empty(cls, v):
        if not v or not v.strip():
            raise ValueError('O texto não pode ser vazio ou conter apenas espaços.')
        return v

class PredictionResponse(BaseModel):
    label: str
    confidence: float | None = None
    processing_time_ms: int