"""Contact addresses come from settings: this repo is public, so none may be written into the code."""

import os
import subprocess
import sys

SCRIPT = "from app.data.sec_edgar_client import HEADERS; print(HEADERS['User-Agent'])"


def _import_with(contact):
    # A fresh process, because the setting is read once at import and other modules share the HEADERS object.
    return subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, check=True,
                          env={**os.environ, "SEC_EDGAR_CONTACT": contact})


def test_the_sec_contact_comes_from_the_setting():
    assert _import_with("Acme ops@example.com").stdout.strip() == "Acme ops@example.com"


def test_a_missing_sec_contact_is_reported_and_no_address_is_sent():
    result = _import_with("")
    assert "@" not in result.stdout
    assert "SEC_EDGAR_CONTACT is not set" in result.stderr
