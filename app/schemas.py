"""HTTP contracts shared by live validation and generated OpenAPI documentation."""
import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from ml.moderation_contract import validate_moderation_result, locate_moderation_evidence
from ml.moderation_policy import validate_execution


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
    evidence: str = Field(description='normal为空；其他标签为待审核原文中逐字连续引用，不代表标签语义已验证。')

    @model_validator(mode='before')
    @classmethod
    def strict_moderation_contract(cls, value):
        # AuditRecord adds text; do not drop or weaken its inherited response fields.
        if isinstance(value,dict):
            extra_fields = set(cls.model_fields)-{'label','confidence','evidence'}
            validate_moderation_result({key:item for key,item in value.items() if key not in extra_fields})
        else:
            validate_moderation_result(value)
        return value


class ModerationFailure(ResponseBody):
    attempt: int = Field(ge=1,le=3)
    kind: Literal['contract','unavailable']
    code: str
    retryable: bool


class ModerationExecution(ResponseBody):
    protocol: Literal['bounded_moderation_attempts_explicit_fallback_v1']
    source: Literal['remote','mock','fallback_mock']
    status: Literal['complete','review_required']
    backend: Literal['mock','local','ollama','dashscope','deepseek','zhipu']
    attempts: int = Field(ge=1,le=3)
    max_attempts: int = Field(ge=1,le=3)
    fallback_attempts: int = Field(ge=0,le=1)
    fallback_policy: Literal['error','mock']
    failures: list[ModerationFailure] = Field(max_length=3)
    retry_delays: list[float] = Field(max_length=2)

    @model_validator(mode='before')
    @classmethod
    def consistent_execution(cls,value):
        validate_execution(value)
        return value


class PublishResponse(ResponseBody):
    audit: AuditResult
    moderation: ModerationExecution
    published: bool
    item_id: str | None = Field(pattern=r'^p[0-9]{8,}$')

    @model_validator(mode='after')
    def consistent_publication(self):
        if self.published != (self.item_id is not None):
            raise ValueError('A published result must have an item_id; a blocked result must not.')
        if self.published != (self.audit.label=='normal' and self.moderation.status=='complete'):
            raise ValueError('Only completed normal moderation can report a successful publication.')
        return self


class RecommendationSource(ResponseBody):
    item_id: str
    title: str
    interaction: float = Field(gt=0, allow_inf_nan=False)
    similarity: float = Field(gt=0, allow_inf_nan=False)
    contribution: float = Field(gt=0, allow_inf_nan=False)

    @model_validator(mode='after')
    def valid_product(self):
        if not math.isclose(self.interaction*self.similarity,self.contribution,rel_tol=5e-6,abs_tol=1e-7):
            raise ValueError('Source contribution must equal interaction times retained similarity.')
        return self


class RecommendationEvidence(ResponseBody):
    protocol: Literal['itemknn_retained_similarity_contributions_v1']
    model: Literal['itemknn','new_content']
    status: Literal['supported','no_history','no_positive_contribution','new_content']
    model_topk: int | None = Field(ge=1)
    ranking_policy: Literal['score_desc_new_posts_first_at_zero_existing_index_asc']
    raw_score: float = Field(ge=0, allow_inf_nan=False)
    reconstructed_score: float = Field(ge=0, allow_inf_nan=False)
    score_residual: float = Field(allow_inf_nan=False)
    history_count: int = Field(ge=0)
    positive_contribution_count: int = Field(ge=0)
    sources: list[RecommendationSource] = Field(max_length=3)
    displayed_contribution_sum: float = Field(ge=0, allow_inf_nan=False)
    omitted_contribution_sum: float = Field(ge=0, allow_inf_nan=False)

    @model_validator(mode='after')
    def consistent_evidence(self):
        def close(a,b):
            return math.isclose(a,b,rel_tol=5e-6,abs_tol=1e-7)
        if (len({s.item_id for s in self.sources})!=len(self.sources)
                or any(a.contribution<b.contribution for a,b in zip(self.sources,self.sources[1:]))
                or self.positive_contribution_count>self.history_count
                or len(self.sources)!=min(3,self.positive_contribution_count)
                or not close(math.fsum(s.contribution for s in self.sources),self.displayed_contribution_sum)
                or not close(self.displayed_contribution_sum+self.omitted_contribution_sum,self.reconstructed_score)
                or not close(self.raw_score,self.reconstructed_score)
                or not close(self.raw_score-self.reconstructed_score,self.score_residual)):
            raise ValueError('Inconsistent recommendation contribution totals.')
        if self.model=='new_content':
            if self.status!='new_content' or self.model_topk is not None or self.positive_contribution_count or self.raw_score:
                raise ValueError('New content must have no learned contribution.')
        else:
            expected = ('supported' if self.positive_contribution_count else
                        'no_history' if self.history_count==0 else 'no_positive_contribution')
            if self.status!=expected or self.model_topk is None:
                raise ValueError('Evidence status must reflect available history/contributions.')
        if (self.positive_contribution_count==len(self.sources) and self.omitted_contribution_sum!=0
                or self.positive_contribution_count>len(self.sources) and self.omitted_contribution_sum<=0
                or self.positive_contribution_count==0 and (self.raw_score!=0 or self.reconstructed_score!=0)):
            raise ValueError('Empty evidence cannot imply a personalized score.')
        return self


class Recommendation(ResponseBody):
    item_id: str
    title: str
    category: Category
    score: float = Field(allow_inf_nan=False)
    reason: str
    evidence: RecommendationEvidence

    @model_validator(mode='after')
    def consistent_score(self):
        if self.score!=round(self.evidence.raw_score,4):
            raise ValueError('Displayed score must round the evidence raw score to four decimals.')
        if any(source.item_id==self.item_id for source in self.evidence.sources):
            raise ValueError('An unread candidate cannot be its own history evidence.')
        return self


class AuditRecord(AuditResult):
    text: str
    moderation: ModerationExecution

    @model_validator(mode='after')
    def evidence_matches_source(self):
        locate_moderation_evidence(self.text,{
            'label':self.label,'confidence':self.confidence,'evidence':self.evidence})
        return self


class CacheStats(ResponseBody):
    policy: Literal['lru_fixed_ttl_v1']
    max_entries: int = Field(ge=1,le=4096,strict=True)
    ttl_seconds: float = Field(gt=0,le=3600,allow_inf_nan=False)
    size: int = Field(ge=0,strict=True)
    hits: int = Field(ge=0,strict=True)
    misses: int = Field(ge=0,strict=True)
    sets: int = Field(ge=0,strict=True)
    evictions: int = Field(ge=0,strict=True)
    expirations: int = Field(ge=0,strict=True)
    invalidations: int = Field(ge=0,strict=True)
    invalidated_entries: int = Field(ge=0,strict=True)
    generation: int = Field(ge=0,strict=True)
    last_invalidation: Literal['none','manual','publication','model_refresh','content_revision']
    content_revision: int | None = Field(ge=0,strict=True)

    @model_validator(mode='after')
    def consistent_counters(self):
        if (self.size>self.max_entries or self.generation!=self.invalidations
                or (self.last_invalidation=='none')!=(self.invalidations==0)):
            raise ValueError('Inconsistent cache statistics.')
        return self


class StatsResponse(ResponseBody):
    users: int = Field(ge=0)
    items: int = Field(ge=0)
    interactions: int = Field(ge=0)
    llm_backend: str
    llm_model: str
    warm_sec: float | None = Field(ge=0, allow_inf_nan=False)
    cache_size: int = Field(ge=0)
    cache: CacheStats

    @model_validator(mode='after')
    def consistent_cache_size(self):
        if self.cache_size!=self.cache.size:
            raise ValueError('Cache size must match its statistics snapshot.')
        return self


class ErrorResponse(ResponseBody):
    detail: str
