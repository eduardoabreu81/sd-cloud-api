"""The providers, in the order the Provider dropdown lists them."""

from __future__ import annotations

from . import civitai, fal, google, novelai, openai, openrouter, replicate, wavespeed
from .base import Provider

PROVIDERS: dict[str, Provider] = {p.id: p for p in (fal.PROVIDER, wavespeed.PROVIDER, replicate.PROVIDER,
                                                    openrouter.PROVIDER, google.PROVIDER, openai.PROVIDER,
                                                    civitai.PROVIDER, novelai.PROVIDER)}
DEFAULT = "fal"


def for_kind(kind: str) -> list[Provider]:
    """The providers the Image / Video switch lists: every one for images, those with video models for videos."""
    return [p for p in PROVIDERS.values() if kind != "video" or p.video]


def get(provider_id: str | None) -> Provider:
    return PROVIDERS.get(provider_id or DEFAULT) or PROVIDERS[DEFAULT]


def split_key(key: str | None) -> tuple[str, str]:
    """'wavespeed:bytedance/seedream-v4' -> ('wavespeed', 'bytedance/seedream-v4'). A key without a known provider
    prefix (saved by version 0 or pasted from older pictures) is a fal endpoint."""
    key = key or ""
    head, sep, rest = key.partition(":")
    if sep and head in PROVIDERS:
        return head, rest
    return DEFAULT, key


def model_key(provider_id: str, endpoint: str) -> str:
    return f"{provider_id}:{endpoint}"
