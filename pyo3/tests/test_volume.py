"""Volume completion over a loopback SQL API and storage endpoint."""

import base64
import errno
import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pyarrow as pa
import pytest

import databricks_sql_kernel as k


def instruction(host, operation, local_file):
    names = ["operation", "presignedUrl", "headers", "localFile"]
    values = [operation, f"{host}/storage", "{}", local_file]
    batch = pa.record_batch([pa.array([value]) for value in values], names=names)
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, batch.schema) as writer:
        writer.write_batch(batch)
    columns = [
        {"name": name, "type_name": "STRING", "type_text": "STRING", "position": i}
        for i, name in enumerate(names)
    ]
    return {
        "statement_id": "00000001-0000-0000-0000-000000000001",
        "status": {"state": "SUCCEEDED"},
        "manifest": {
            "is_volume_operation": True,
            "format": "ARROW_STREAM",
            "schema": {"column_count": len(names), "columns": columns},
            "total_chunk_count": 1,
            "total_row_count": 1,
        },
        "result": {
            "chunk_index": 0,
            "row_offset": 0,
            "row_count": 1,
            "attachment": base64.b64encode(sink.getvalue().to_pybytes()).decode(),
        },
    }


@contextmanager
def volume_api(operation, local_file):
    stored = {}

    class Handler(BaseHTTPRequestHandler):
        def reply(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            path = self.path.split("?")[0]
            response = {}
            if path.endswith("/sessions"):
                response = {"session_id": "00000000-0000-0000-0000-000000000001"}
            elif path.startswith("/api/2.0/sql/statements") and self.command != "DELETE":
                response = instruction(host, operation, local_file)
            elif path == "/storage":
                if self.command == "PUT":
                    stored["body"] = body
                response = stored.get("body", b"downloaded")
            encoded = response if isinstance(response, bytes) else json.dumps(response).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        do_POST = do_GET = do_PUT = do_DELETE = reply

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    host = f"http://127.0.0.1:{server.server_port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    session = k.Session(
        host=host,
        http_path="/sql/1.0/warehouses/0000000000000001",
        access_token="test-token",
        telemetry_enabled=False,
        request_timeout_secs=2,
        retry_max_attempts=1,
    )
    try:
        yield session, stored
    finally:
        session.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def statement(session):
    statement = session.statement()
    statement.set_sql("VOLUME")
    return statement


@pytest.mark.parametrize("asynchronous", [False, True])
def test_get_writes_the_downloaded_file(tmp_path, asynchronous):
    destination = tmp_path / "file"
    with volume_api("GET", str(destination)) as (session, _):
        stmt = statement(session)
        # Dropping the submitted handle would stop its transfer, so keep it.
        submitted = stmt.submit() if asynchronous else None
        result = submitted.await_result() if asynchronous else stmt.execute()
        assert result.is_volume_operation
        outcome = result.complete_volume_operation([str(tmp_path)], False)
        assert outcome == k.VolumeCompletion.Completed
        assert destination.read_bytes() == b"downloaded"


def test_stream_put_waits_for_caller_bytes():
    with volume_api("PUT", "__input_stream__") as (session, stored):
        executed = statement(session).execute()
        assert executed.complete_volume_operation([], False) == k.VolumeCompletion.NeedsInputStream
        outcome = executed.complete_volume_operation([], False, b"\x00\xffdata")
        assert outcome == k.VolumeCompletion.Completed
        assert stored["body"] == b"\x00\xffdata"


def test_local_file_errors_carry_the_os_error_and_path(tmp_path):
    missing = tmp_path / "missing"
    with volume_api("PUT", str(missing)) as (session, _):
        executed = statement(session).execute()
        with pytest.raises(k.KernelError) as raised:
            executed.complete_volume_operation([str(tmp_path)], False)
        assert raised.value.error_code == "VOLUME_LOCAL_FILE_ERROR"
        assert raised.value.local_os_error == errno.ENOENT
        assert raised.value.local_path == str(missing)
        executed.close()
        with pytest.raises(k.KernelError) as closed:
            executed.complete_volume_operation([str(tmp_path)], False)
        assert closed.value.local_os_error is None
        assert closed.value.local_path is None
