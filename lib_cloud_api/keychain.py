"""API keys in the system keychain, through the keyring package: Windows Credential Manager, the macOS Keychain, or
the Secret Service (GNOME Keyring, KWallet) on a Linux desktop. Where there is no keychain (a Linux server, a pod
without a desktop) available() is False, and the key stays in config.json as before.

Settings → Cloud API keeps one password box per provider: a key typed there moves to the keychain when the settings
are applied, and the box (and config.json) is emptied. Typing a single "-" forgets the stored key.
"""

from __future__ import annotations

SERVICE = "sd-cloud-api"
FORGET = "-"

_backend = None
_checked = False


def _keyring():
    """The keyring module when a real keychain is behind it, else None (checked once)."""
    global _backend, _checked
    if _checked:
        return _backend
    _checked = True
    try:
        import keyring
        from keyring.backends import chainer, fail

        ring = keyring.get_keyring()
        if isinstance(ring, fail.Keyring) or type(ring).__module__.endswith(".null"):
            return None
        if isinstance(ring, chainer.ChainerBackend) and not ring.backends:
            return None
        _backend = keyring
    except Exception:  # not installed, or no usable backend
        _backend = None
    return _backend


def available() -> bool:
    return _keyring() is not None


def name() -> str:
    """What the keychain is called on this system, for labels."""
    import sys

    if sys.platform == "win32":
        return "Windows Credential Manager"
    if sys.platform == "darwin":
        return "macOS Keychain"
    return "system keychain"


def get(provider_id: str) -> str:
    ring = _keyring()
    if ring is None:
        return ""
    try:
        return (ring.get_password(SERVICE, provider_id) or "").strip()
    except Exception:
        return ""


def put(provider_id: str, value: str) -> bool:
    ring = _keyring()
    if ring is None or not value:
        return False
    try:
        ring.set_password(SERVICE, provider_id, value)
        return True
    except Exception:
        return False


def forget(provider_id: str) -> bool:
    ring = _keyring()
    if ring is None:
        return False
    try:
        ring.delete_password(SERVICE, provider_id)
        return True
    except Exception:  # nothing stored
        return False
