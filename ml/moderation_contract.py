"""Standard-library contract for untrusted moderation output, independent of HTTP."""
import json
import math


PROTOCOL = 'strict_moderation_json_v1'
MAX_TEXT_LENGTH = 2000
MAX_OUTPUT_LENGTH = 16384
MODERATION_SCHEMA = {
    'type':'object','additionalProperties':False,
    'required':['label','confidence','evidence'],
    'properties':{
        'label':{'type':'string','enum':['normal','ad','abuse','privacy']},
        'confidence':{'type':'number','minimum':0,'maximum':1},
        'evidence':{'type':'string','maxLength':MAX_TEXT_LENGTH},
    },
    'allOf':[{'if':{'properties':{'label':{'const':'normal'}}},
              'then':{'properties':{'evidence':{'const':''}}},
              'else':{'properties':{'evidence':{'minLength':1,'pattern':r'\S'}}}}],
}


class ModerationContractError(ValueError):
    """Safe reason code only: never include model output, input text or secrets."""


class ModerationUnavailableError(RuntimeError):
    """Moderation transport/envelope failed; no moderation decision exists."""

    def __init__(self, code, *, retryable=True):
        super().__init__(code)
        self.retryable = retryable


def validate_moderation_result(value):
    """Validate fields without coercion, trimming, evidence replacement or defaults.

    This checks structure/label-evidence consistency, not whether a quote is
    present in the source, relevant to a label, or a correct semantic decision.
    """
    if type(value) is not dict or set(value)!={'label','confidence','evidence'}:
        raise ModerationContractError('invalid_fields')
    label,confidence,evidence = (value[key] for key in ('label','confidence','evidence'))
    if type(label) is not str or label not in ('normal','ad','abuse','privacy'):
        raise ModerationContractError('invalid_label')
    if type(confidence) not in (int,float) or not 0<=confidence<=1 or not math.isfinite(confidence):
        raise ModerationContractError('invalid_confidence')
    if type(evidence) is not str or len(evidence)>MAX_TEXT_LENGTH:
        raise ModerationContractError('invalid_evidence')
    if (label=='normal' and evidence!='') or (label!='normal' and not evidence.strip()):
        raise ModerationContractError('inconsistent_evidence')
    # Reject lone surrogates which cannot be returned as UTF-8 JSON by the API.
    try:
        evidence.encode('utf-8')
    except UnicodeError:
        raise ModerationContractError('invalid_evidence') from None
    return {'label':label,'confidence':float(confidence),'evidence':evidence}


def parse_moderation_json(raw):
    """Accept exactly one plain JSON object; no prose/fence/substring salvage."""
    if type(raw) is not str or not raw.strip() or len(raw)>MAX_OUTPUT_LENGTH:
        raise ModerationContractError('invalid_output')

    def pairs(entries):
        result = {}
        for key,value in entries:
            if key in result:
                raise ModerationContractError('duplicate_field')
            result[key]=value
        return result

    def invalid_constant(value):
        raise ModerationContractError('nonfinite_number')

    try:
        value = json.loads(raw,object_pairs_hook=pairs,parse_constant=invalid_constant)
    except ModerationContractError:
        raise
    except (ValueError,RecursionError):
        raise ModerationContractError('invalid_json') from None
    return validate_moderation_result(value)


def validate_moderation_text(text):
    """Check the original source before any remote request, without changing it."""
    if type(text) is not str or not text.strip() or len(text)>MAX_TEXT_LENGTH:
        raise ModerationContractError('invalid_input')
    try:
        text.encode('utf-8')
    except UnicodeError:
        raise ModerationContractError('invalid_input') from None
    return text


def locate_moderation_evidence(text, value):
    """Return the first exact quote's [start, end) code-point offsets, or None.

    No normalization, trimming, fuzzy matching or quote replacement is allowed.
    Source presence does not establish relevance, label accuracy or completeness.
    """
    validate_moderation_text(text)
    result = validate_moderation_result(value)
    if result['label']=='normal':
        return None
    start = text.find(result['evidence'])
    if start<0:
        raise ModerationContractError('evidence_not_in_text')
    return start,start+len(result['evidence'])
