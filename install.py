"""Installs keyring, which keeps the API keys in the system keychain instead of config.json."""

import launch

if not launch.is_installed("keyring"):
    launch.run_pip("install keyring", "keyring for sd-cloud-api")
