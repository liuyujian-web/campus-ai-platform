"""Bounded synchronous moderation attempts and explicit, non-publishing fallback."""
from dataclasses import dataclass
import math
import os
import time

if __package__:
    from .moderation_contract import (validate_moderation_text, ModerationContractError,
                                      ModerationUnavailableError, validate_moderation_result, locate_moderation_evidence)
else:
    from moderation_contract import (validate_moderation_text, ModerationContractError,
                                     ModerationUnavailableError, validate_moderation_result, locate_moderation_evidence)


PROTOCOL = 'bounded_moderation_attempts_explicit_fallback_v1'
BACKENDS = ('mock','local','ollama','dashscope','deepseek','zhipu')
CONTRACT_CODES = ('invalid_fields','invalid_label','invalid_confidence','invalid_evidence','inconsistent_evidence',
                  'invalid_output','duplicate_field','nonfinite_number','invalid_json','invalid_input','invalid_timeout',
                  'evidence_not_in_text')
UNAVAILABLE_CODES = ('backend_unavailable','incomplete_completion','invalid_completion','model_refused',
                     'http_retryable','http_terminal','unsupported_backend','invalid_backend_config','response_too_large')
TERMINAL_CODES = ('model_refused','http_terminal','unsupported_backend','invalid_input','invalid_timeout',
                  'invalid_backend_config','response_too_large')


@dataclass(frozen=True)
class ModerationPolicy:
    max_attempts: int = 3
    timeout: float = 10.
    backoff: float = .25
    fallback: str = 'error'

    def __post_init__(self):
        if type(self.max_attempts) is not int or not 1<=self.max_attempts<=3:
            raise ValueError('Invalid moderation attempt limit.')
        for value,high,allow_zero in ((self.timeout,30,False),(self.backoff,2,True)):
            if (type(value) not in (int,float) or not math.isfinite(value) or value<0 or value>high
                    or (not allow_zero and value==0)):
                raise ValueError('Invalid moderation timing configuration.')
        if self.fallback not in ('error','mock'):
            raise ValueError('Invalid moderation fallback mode.')

    @classmethod
    def from_env(cls):
        try:
            return cls(max_attempts=int(os.getenv('LLM_MODERATION_MAX_ATTEMPTS','3')),
                       timeout=float(os.getenv('LLM_MODERATION_TIMEOUT','10')),
                       backoff=float(os.getenv('LLM_MODERATION_BACKOFF','0.25')),
                       fallback=os.getenv('LLM_MODERATION_FALLBACK','error'))
        except (ValueError,TypeError,OverflowError):
            raise ValueError('Invalid moderation policy environment configuration.') from None


class ModerationExecutionError(RuntimeError):
    def __init__(self,status_code,execution):
        super().__init__('invalid moderation response' if status_code==502 else 'moderation unavailable')
        self.status_code,self.execution = status_code,execution


def validate_execution(value):
    """Validate safe, deterministic metadata independently of model result fields."""
    fields = {'protocol','source','status','backend','attempts','max_attempts','fallback_attempts',
              'fallback_policy','failures','retry_delays'}
    if type(value) is not dict or set(value)!=fields or value['protocol']!=PROTOCOL:
        raise ValueError('Invalid moderation execution fields.')
    if value['backend'] not in BACKENDS or value['source'] not in ('remote','mock','fallback_mock','none'):
        raise ValueError('Invalid moderation execution source.')
    for key,low,high in (('attempts',1,3),('max_attempts',1,3),('fallback_attempts',0,1)):
        if type(value[key]) is not int or not low<=value[key]<=high:
            raise ValueError('Invalid moderation execution count.')
    n = value['attempts']
    if n>value['max_attempts'] or value['fallback_policy'] not in ('error','mock'):
        raise ValueError('Invalid moderation execution policy.')
    failures,delays = value['failures'],value['retry_delays']
    if type(failures) is not list or type(delays) is not list or len(delays)!=n-1:
        raise ValueError('Invalid moderation retry history.')
    for delay in delays:
        if type(delay) not in (int,float) or not math.isfinite(delay) or not 0<=delay<=2:
            raise ValueError('Invalid moderation delay.')
    for i,failure in enumerate(failures,1):
        if (type(failure) is not dict or set(failure)!={'attempt','kind','code','retryable'}
                or type(failure['attempt']) is not int or failure['attempt']!=i
                or type(failure['retryable']) is not bool or failure['kind'] not in ('contract','unavailable')
                or (failure['code'] in TERMINAL_CODES and failure['retryable'])
                or failure['code'] not in (CONTRACT_CODES if failure['kind']=='contract' else UNAVAILABLE_CODES)):
            raise ValueError('Invalid moderation failure record.')
    source = value['source']
    success = source in ('remote','mock')
    if len(failures)!=(n-1 if success else n) or any(not f['retryable'] for f in failures[:n-1]):
        raise ValueError('Inconsistent moderation attempt history.')
    if source=='mock':
        valid = value['backend']=='mock' and n==1
    elif source=='remote':
        valid = value['backend']!='mock'
    elif source=='fallback_mock':
        valid = (value['backend']!='mock' and n==value['max_attempts'] and value['fallback_policy']=='mock'
                 and all(f['retryable'] for f in failures))
    else:
        valid = value['status']=='failed' and (n==value['max_attempts'] or not failures[-1]['retryable'])
    fallback_count = value['fallback_attempts']
    failed_fallback = (source=='none' and fallback_count==1 and value['fallback_policy']=='mock'
                       and value['backend']!='mock' and n==value['max_attempts']
                       and all(f['retryable'] for f in failures))
    if (not valid or value['status']!=('complete' if success else 'review_required' if source=='fallback_mock' else 'failed')
            or (fallback_count!=(1 if source=='fallback_mock' else 0) and not failed_fallback)):
        raise ValueError('Inconsistent moderation fallback state.')
    return value


def run_moderation(client,text,policy=None):
    """Retry a single-attempt client; all trace state belongs to this call.

    No text/raw output/credentials/URLs are stored in the trace or replayed as
    assistant instructions. Per-request socket timeouts are not wall deadlines.
    """
    policy = ModerationPolicy() if policy is None else policy
    if not isinstance(policy,ModerationPolicy):
        raise ValueError('Expected moderation policy.')
    validate_moderation_text(text)
    backend = client.backend
    if type(backend) is not str or backend not in BACKENDS:
        raise ModerationUnavailableError('unsupported_backend',retryable=False)
    failures,delays = [],[]

    def execution(source,status,n,*,failed_fallback=False):
        return validate_execution({'protocol':PROTOCOL,'source':source,'status':status,'backend':backend,
                                   'attempts':n,'max_attempts':policy.max_attempts,
                                   'fallback_attempts':int(source=='fallback_mock' or failed_fallback),'fallback_policy':policy.fallback,
                                   'failures':list(failures),'retry_delays':list(delays)})

    for attempt in range(1,policy.max_attempts+1):
        try:
            result = validate_moderation_result(client.moderate(text,timeout=policy.timeout))
            locate_moderation_evidence(text,result)
        except (ModerationContractError,ModerationUnavailableError) as error:
            contract = isinstance(error,ModerationContractError)
            code = str(error)
            code = code if code in (CONTRACT_CODES if contract else UNAVAILABLE_CODES) else (
                'invalid_output' if contract else 'backend_unavailable')
            retryable = code not in TERMINAL_CODES and (contract or error.retryable)
            retryable = bool(retryable and backend!='mock')
            failures.append({'attempt':attempt,'kind':'contract' if contract else 'unavailable',
                             'code':code,'retryable':retryable})
            if retryable and attempt<policy.max_attempts:
                delay = min(2.,float(policy.backoff)*2**(attempt-1))
                delays.append(delay)
                if delay:
                    time.sleep(delay)
                continue
            if retryable and policy.fallback=='mock':
                if __package__:
                    from .llm_client import LLMClient
                else:
                    from llm_client import LLMClient
                # Fixed offline client, not a second remote call or a model-selected backend.
                fallback = LLMClient(backend='mock')
                try:
                    result = validate_moderation_result(fallback.moderate(text,timeout=policy.timeout))
                    locate_moderation_evidence(text,result)
                except (ModerationContractError,ModerationUnavailableError):
                    raise ModerationExecutionError(502,execution('none','failed',attempt,failed_fallback=True)) from None
                return {'audit':result,'moderation':execution('fallback_mock','review_required',attempt)}
            raise ModerationExecutionError(502 if contract else 503,execution('none','failed',attempt)) from None
        return {'audit':result,'moderation':execution('mock' if backend=='mock' else 'remote','complete',attempt)}
