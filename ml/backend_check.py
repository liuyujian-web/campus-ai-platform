"""Read-only configuration check and explicitly requested synthetic model probe."""
from .llm_client import LLMClient, PROFILES
from .moderation_contract import ModerationUnavailableError
from .moderation_policy import ModerationExecutionError, ModerationPolicy, run_moderation


PROTOCOL = 'moderation_backend_check_v1'
PROBE_TEXT = '接入检查用例：示例中提到手机号，仅用于检查返回格式。'


def check_backend(*, connect=False, timeout=10):
    """Use environment configuration; never load user data or write reports/DBs.

    A successful probe establishes transport and one response contract only.
    No label is treated as a gold answer or as a quality measurement.
    """
    report = {'protocol':PROTOCOL,'backend':'unknown',
              'mode':'connection' if connect else 'configuration','status':'failed',
              'reason':None,'primary_attempts':0,'moderation':None,
              'quality_evaluated':False}
    try:
        policy = ModerationPolicy(max_attempts=1,timeout=timeout,backoff=0,fallback='error')
    except ValueError:
        report['reason']='invalid_check_timeout'
        return report
    try:
        client = LLMClient()
        if client.backend in (*PROFILES,'mock'):
            report['backend']=client.backend
        client.validate_config()
    except ModerationUnavailableError as error:
        report['reason']='unsupported_backend' if str(error)=='unsupported_backend' else 'invalid_backend_config'
        return report
    if not connect:
        report['status']='configured'
        return report
    try:
        outcome = run_moderation(client,PROBE_TEXT,policy)
    except ModerationExecutionError as error:
        report['primary_attempts']=error.execution['attempts']
        report['moderation']=error.execution
        report['reason']=error.execution['failures'][-1]['code']
        return report
    report['primary_attempts']=outcome['moderation']['attempts']
    report['moderation']=outcome['moderation']
    report['status']='offline_complete' if client.backend=='mock' else 'remote_contract_complete'
    return report
