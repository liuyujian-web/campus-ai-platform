"""HTTP contracts shared by live validation and generated OpenAPI documentation."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


Category = Literal['课程资料', '社团活动', '二手交易', '失物招领', '讲座信息', '社群动态']
ModerationLabel = Literal['normal', 'ad', 'abuse', 'privacy']


class RequestBody(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)


class LoginBody(RequestBody):
    user_id: str = Field(min_length=1, max_length=32, strict=True)


class PublishBody(LoginBody):
    text: str = Field(min_length=4, max_length=2000, strict=True)
    category: Category = '社群动态'


class ResponseBody(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)


class LoginResponse(ResponseBody):
    user_id: str
    name: str


class AuditResult(ResponseBody):
    label: ModerationLabel
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False)
    evidence: str


class PublishResponse(ResponseBody):
    audit: AuditResult
    published: bool
    item_id: str | None = Field(pattern=r'^p[0-9]{8,}$')

    @model_validator(mode='after')
    def consistent_publication(self):
        if self.published != (self.item_id is not None):
            raise ValueError('A published result must have an item_id; a blocked result must not.')
        if self.published != (self.audit.label == 'normal'):
            raise ValueError('Only normal moderation results can report a successful publication.')
        return self


class Recommendation(ResponseBody):
    item_id: str
    title: str
    category: Category
    score: float = Field(allow_inf_nan=False)
    reason: str


class AuditRecord(AuditResult):
    text: str


class StatsResponse(ResponseBody):
    users: int = Field(ge=0)
    items: int = Field(ge=0)
    interactions: int = Field(ge=0)
    llm_backend: str
    llm_model: str
    warm_sec: float | None = Field(ge=0, allow_inf_nan=False)
    cache_size: int = Field(ge=0)


class ErrorResponse(ResponseBody):
    detail: str
