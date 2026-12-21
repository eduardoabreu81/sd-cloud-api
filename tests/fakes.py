"""A scripted stand-in for requests.Session: answers per (method, url), each call taking the next answer."""


class Resp:
    def __init__(self, code=200, body=None, content=b""):
        self.status_code, self._body, self.content = code, body, content
        self.text = "" if body is None else str(body)

    def json(self):
        if self._body is None:
            raise ValueError("no json")
        return self._body


class Session:
    def __init__(self, script):
        self.script = {k: list(v) for k, v in script.items()}
        self.calls = []

    def request(self, method, url, **kw):
        self.calls.append((method, url, kw))
        queue = self.script[(method, url)]
        return queue.pop(0) if len(queue) > 1 else queue[0]

    def post(self, url, **kw):
        return self.request("POST", url, **kw)

    def get(self, url, **kw):
        return self.request("GET", url, **kw)

    def put(self, url, **kw):
        return self.request("PUT", url, **kw)

    def sent(self, method, url):
        return [kw for m, u, kw in self.calls if m == method and u == url]
