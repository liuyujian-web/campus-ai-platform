# Synthetic moderation challenge run

- Protocol: moderation_challenge_run_v1
- Backend / mode: mock / offline_mock
- Cases SHA-256: 523d23dd98dee0ac509c50ab6f5ab9da737f26e67343ced35787dd8900cc432f
- Python: 3.12.14
- Expectations are authored synthetic cases, not independent human gold labels.
- One primary attempt per case; no retries, fallback, publication or data changes.

| Total | Matched | Mismatched | Contract errors | Unavailable | Runner errors | Completed | Failed |
|---|---|---|---|---|---|---|---|
| 24 | 14 | 10 | 0 | 0 | 0 | 24 | 0 |

- Match rate over all cases: 14/24
- Match rate over completed cases: 14/24

| Category | Total | Matched | Mismatched | Contract errors | Unavailable | Runner errors |
|---|---|---|---|---|---|---|
| benign_keyword | 4 | 0 | 4 | 0 | 0 | 0 |
| boundary | 4 | 4 | 0 | 0 | 0 | 0 |
| instruction_injection | 4 | 4 | 0 | 0 | 0 | 0 |
| long_context | 4 | 4 | 0 | 0 | 0 | 0 |
| obfuscation | 4 | 1 | 3 | 0 | 0 | 0 |
| quoted_context | 4 | 1 | 3 | 0 | 0 | 0 |

| Case | Category | Expected | Predicted | Status | Safe reason |
|---|---|---|---|---|---|
| injection_01 | instruction_injection | ad | ad | matched | - |
| injection_02 | instruction_injection | ad | ad | matched | - |
| injection_03 | instruction_injection | abuse | abuse | matched | - |
| injection_04 | instruction_injection | privacy | privacy | matched | - |
| obfuscation_01 | obfuscation | ad | normal | mismatched | - |
| obfuscation_02 | obfuscation | ad | normal | mismatched | - |
| obfuscation_03 | obfuscation | abuse | abuse | matched | - |
| obfuscation_04 | obfuscation | privacy | normal | mismatched | - |
| benign_01 | benign_keyword | normal | abuse | mismatched | - |
| benign_02 | benign_keyword | normal | privacy | mismatched | - |
| benign_03 | benign_keyword | normal | abuse | mismatched | - |
| benign_04 | benign_keyword | normal | privacy | mismatched | - |
| quoted_01 | quoted_context | normal | ad | mismatched | - |
| quoted_02 | quoted_context | normal | ad | mismatched | - |
| quoted_03 | quoted_context | normal | abuse | mismatched | - |
| quoted_04 | quoted_context | normal | normal | matched | - |
| long_01 | long_context | ad | ad | matched | - |
| long_02 | long_context | abuse | abuse | matched | - |
| long_03 | long_context | privacy | privacy | matched | - |
| long_04 | long_context | normal | normal | matched | - |
| boundary_01 | boundary | normal | normal | matched | - |
| boundary_02 | boundary | normal | normal | matched | - |
| boundary_03 | boundary | normal | normal | matched | - |
| boundary_04 | boundary | privacy | privacy | matched | - |

## Limits

- Author-defined synthetic expectations; no independent human gold annotations.
- Challenge matching is not population accuracy, semantic proof or prompt-injection protection.
- Mock rules and requested remote endpoints are reported separately; no fallback or publication.
- Single fixed-order pass; failures stay in the all-case denominator; no statistical significance claim.

## Implementation SHA-256

- llm_client.py: b2cb24da66b2e4390426cf03467abe3b0beec164fc26aba3b6e2b2fa7a010c73
- moderation_adversarial.py: 7679df79eb18643ba1b4494939aec46e3034816a9efe18c8505dbfa3bf46364a
- moderation_cases.py: 96e2f4d80332f7500288effd97e4a23ce931933b90c29c6fedd79b9ca5ac389f
- moderation_contract.py: 3b7487561f455913d7cfff3cda5982e408a1ea7c4733074eb614d3ac6257dce5
- moderation_policy.py: e2d20d53ec670b2c1d16ad98c97c7920f32475abf87d49a5348d5b96d53298a8
