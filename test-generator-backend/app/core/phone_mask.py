"""Phone numbers in LOG lines: only the last 4 digits. Used by the WhatsApp flow / worker / sender log lines.
Never applied to what is sent to WhatsApp or stored for the flow (sessions, payloads, file names)."""
import re

# A WhatsApp number in a log line: 10-15 digits, optionally +, spaces or dashes inside ("919876543210",
# "+91 98765-43210"). Shorter digit runs (ids, counts, line numbers) are left alone.
_PHONE_RE = re.compile(r"(?<![\w*])\+?\d(?:[ \-]?\d){9,14}(?!\w)")


def mask_phone(phone) -> str:
    """'919876543210' -> '********3210'. Fewer than 5 digits -> all masked."""
    digits = re.sub(r"\D", "", str(phone or ""))
    if len(digits) <= 4:
        return "*" * len(digits)
    return "*" * (len(digits) - 4) + digits[-4:]


def mask_phones(text, *phones) -> str:
    """Every known phone (exact string) and every 10-15 digit run in `text` -> last 4 digits only."""
    out = str(text)
    for p in phones:
        if p and len(re.sub(r"\D", "", str(p))) > 4:
            out = out.replace(str(p), mask_phone(p))
    return _PHONE_RE.sub(lambda m: mask_phone(m.group(0)), out)
