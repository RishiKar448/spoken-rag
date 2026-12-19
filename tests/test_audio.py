import httpx

from spokenrag import audio


def test_download_resumes_after_a_dropped_connection(tmp_path, monkeypatch):
    body, calls = b"0123456789", []

    class Broken(httpx.SyncByteStream):
        def __iter__(self):
            yield body[:4]
            raise httpx.ReadError("dropped")

    def server(request):
        calls.append(request.headers.get("range"))
        if len(calls) == 1:
            return httpx.Response(200, stream=Broken())
        return httpx.Response(206, stream=httpx.ByteStream(body[4:]))

    client = httpx.Client(transport=httpx.MockTransport(server))
    monkeypatch.setattr(audio.httpx, "stream", client.stream)
    monkeypatch.setattr(audio.time, "sleep", lambda s: None)
    got = audio.download("https://example.org/a.mp4", tmp_path / "a.mp4")
    assert got.read_bytes() == body and calls == [None, "bytes=4-"]
