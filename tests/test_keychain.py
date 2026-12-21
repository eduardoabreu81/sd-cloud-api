import sys
import types

import pytest

from lib_cloud_api import forge, keychain, providers


class FakeRing:
    def __init__(self):
        self.store = {}

    def get_password(self, service, user):
        return self.store.get((service, user))

    def set_password(self, service, user, value):
        self.store[(service, user)] = value

    def delete_password(self, service, user):
        if (service, user) not in self.store:
            raise KeyError(user)
        del self.store[(service, user)]


class FakeOpts:
    def __init__(self, data):
        self.data = dict(data)
        self.saved = 0

    def __getattr__(self, key):
        return self.__dict__["data"].get(key)

    def save(self, filename):
        self.saved += 1


@pytest.fixture
def webui(monkeypatch):
    ring = FakeRing()
    monkeypatch.setattr(keychain, "_keyring", lambda: ring)
    opts = FakeOpts({})
    shared = types.SimpleNamespace(opts=opts, config_filename="config.json")
    monkeypatch.setitem(sys.modules, "modules", types.SimpleNamespace(shared=shared))
    monkeypatch.setitem(sys.modules, "modules.shared", shared)
    for env in ("OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(env, raising=False)
    return ring, opts


def test_a_key_typed_in_settings_moves_to_the_keychain(webui):
    ring, opts = webui
    openai = providers.get("openai")
    opts.data[openai.key_setting] = "  sk-test  "
    forge.store_key(openai)
    assert ring.store[(keychain.SERVICE, "openai")] == "sk-test"
    assert opts.data[openai.key_setting] == ""
    assert forge.provider_key("openai") == "sk-test"


def test_a_dash_forgets_the_stored_key(webui, monkeypatch):
    ring, opts = webui
    openai = providers.get("openai")
    ring.set_password(keychain.SERVICE, "openai", "sk-old")
    opts.data[openai.key_setting] = "-"
    forge.store_key(openai)
    assert (keychain.SERVICE, "openai") not in ring.store and opts.data[openai.key_setting] == ""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
    assert forge.provider_key("openai") == "sk-env"


def test_keys_left_in_config_json_move_at_start(webui):
    ring, opts = webui
    opts.data.update({"cloud_api_openrouter_key": "sk-or", "cloud_api_openai_key": ""})
    forge.move_keys_to_keychain()
    assert ring.store == {(keychain.SERVICE, "openrouter"): "sk-or"}
    assert opts.data["cloud_api_openrouter_key"] == "" and opts.saved == 1


def test_without_a_keychain_the_key_stays_in_settings(webui, monkeypatch):
    _ring, opts = webui
    monkeypatch.setattr(keychain, "_keyring", lambda: None)
    openai = providers.get("openai")
    opts.data[openai.key_setting] = "sk-plain"
    forge.store_key(openai)
    forge.move_keys_to_keychain()
    assert opts.data[openai.key_setting] == "sk-plain" and opts.saved == 0
    assert forge.provider_key("openai") == "sk-plain"
    assert "plain text" in forge.key_label(openai)
    opts.data[openai.key_setting] = "-"
    forge.store_key(openai)
    assert opts.data[openai.key_setting] == "" and forge.provider_key("openai") == ""


def test_accordion_choices_are_written_to_config_json(webui):
    _ring, opts = webui
    forge.remember(cloud_api_provider_img2img="google")
    assert opts.data["cloud_api_provider_img2img"] == "google" and opts.saved == 1
    forge.remember(cloud_api_provider_img2img="google")
    assert opts.saved == 1  # nothing changed, nothing written
