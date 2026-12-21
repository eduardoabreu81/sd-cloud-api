"""Errors shown to the person as they are: every message is already written for them."""


class CloudError(Exception):
    pass


class Interrupted(CloudError):
    pass
