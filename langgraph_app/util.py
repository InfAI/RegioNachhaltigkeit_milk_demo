from datetime import datetime
from typing import Optional

def _build_full_date(day_or_date_str: str, date_context: Optional[str]) -> str:
    """
    If date_context is None, assume day_or_date_str already is a full ISO date.
    If date_context is 'YYYY-MM' and day_or_date_str is a day number, combine them.
    """
    day_or_date_str = day_or_date_str.strip()

    if not date_context:
        # Assume already full date like '2025-02-01'
        return day_or_date_str

    # date_context like '2025-02'
    year, month = date_context.split("-")
    day = int(day_or_date_str)
    d = datetime(int(year), int(month), day)
    return d.date().isoformat()  # '2025-02-01'


def _parse_number(value: str):
    """
    Parses German-style numeric strings like '14141,4' -> 14141.4.
    Returns int, float, or the original string if parsing fails.
    """
    v = value.strip()
    if v == "":
        return None

    # Replace decimal comma with dot
    v = v.replace(",", ".")

    # Try int if no decimal point
    if "." not in v:
        try:
            return int(v)
        except ValueError:
            pass

    # Try float
    try:
        return float(v)
    except ValueError:
        return value  # fallback, leave as string
