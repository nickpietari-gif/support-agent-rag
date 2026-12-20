"""Tools the support agent can call."""

import csv
from pathlib import Path


def get_order_status(order_id: str, email: str, *, orders_file: Path) -> dict[str, str | bool]:
    """Return the order's status, only if both the order id and the email match.

    A wrong email and an unknown order give the same result, so nothing leaks.
    """
    wanted_email = email.strip().casefold()
    with orders_file.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["order_id"] == order_id and row["email"].strip().casefold() == wanted_email:
                details = {key: value for key, value in row.items() if key != "email"}
                return {"found": True, **details}
    return {"found": False}
