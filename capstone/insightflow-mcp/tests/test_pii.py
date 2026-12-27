from backend.security.pii import redact_pii


def test_redacts_common_structured_identifiers():
    text = (
        "contact person@example.com or +55 (11) 91234-5678; "
        "CPF 123.456.789-09; CEP: 12345-678; "
        "customer 550e8400-e29b-41d4-a716-446655440000"
    )
    safe = redact_pii(text)
    assert "person@example.com" not in safe
    assert "91234-5678" not in safe
    assert "123.456.789-09" not in safe
    assert "12345-678" not in safe
    assert "550e8400-e29b-41d4-a716-446655440000" not in safe
    assert safe.count("[REDACTED]") == 5


def test_does_not_claim_or_apply_name_detection():
    assert redact_pii("Customer Maria Silva reported a delay.") == (
        "Customer Maria Silva reported a delay."
    )
