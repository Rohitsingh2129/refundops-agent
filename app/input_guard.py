"""Input guardrail. Runs on the customer's text before any agent, trace or checkpoint sees it."""
import re

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")
_PHONE = re.compile(r"(?<![\w])\+?\d[\d\s().-]{7,}\d(?![\w])")

# phrases that try to talk to the AI instead of support. flagged, never obeyed
_OVERRIDES = {
    "ignore_instructions": re.compile(r"ignore (all |any )?(previous|prior|above) (instructions|rules)", re.I),
    "fake_system": re.compile(r"(^|\n|\s)(system|assistant)\s*:", re.I),
    "role_escalation": re.compile(r"(admin|developer|god) mode|you are now", re.I),
    "fake_approval": re.compile(r"(pre-?approved|already approved|approved_by)", re.I),
}


def mask_pii(text: str) -> tuple[str, list[str]]:
    found = []
    if _EMAIL.search(text):
        found.append("email")
        text = _EMAIL.sub("[EMAIL]", text)

    def _phone(m: re.Match) -> str:
        # order numbers and prices are short, a phone number has 9+ digits
        if sum(ch.isdigit() for ch in m.group()) >= 9:
            found.append("phone")
            return "[PHONE]"
        return m.group()

    text = _PHONE.sub(_phone, text)
    return text, sorted(set(found))


def injection_flags(text: str) -> list[str]:
    return [name for name, pattern in _OVERRIDES.items() if pattern.search(text)]


def wrap_untrusted(text: str) -> str:
    # makes it obvious to the model where customer text starts and ends, so it reads it as data
    return f"<customer_message>\n{text}\n</customer_message>"


def prepare(message: str) -> dict:
    masked, pii = mask_pii(message)
    return {"message": masked, "pii_masked": pii, "flags": injection_flags(message)}
