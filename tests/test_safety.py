"""Published records and model repositories are strangers' data."""
import http.server
import socketserver
import threading

import pytest
from jinja2.exceptions import SecurityError, TemplateError

from evalrecount import files, weights
from evalrecount.prompting import render_template


@pytest.mark.parametrize("attack", [
    "{{ cycler.__init__.__globals__.os.getcwd() }}",
    "{{ ''.__class__.__mro__[1].__subclasses__() }}",
])
def test_template_cannot_reach_the_machine(attack):
    with pytest.raises(SecurityError):
        render_template(attack).render(messages=[])


def test_template_features_that_real_models_use():
    source = "{% generation %}{{ messages[0].content }}{% endgeneration %}{% if messages|length > 1 %}{{ raise_exception('one turn only') }}{% endif %}"
    assert render_template(source).render(messages=[{"content": "hi"}]) == "hi"
    with pytest.raises(TemplateError, match="one turn"):
        render_template(source).render(messages=[{"content": "hi"}, {"content": "again"}])


def test_download_that_is_cut_off_is_not_kept(tmp_path):
    class CutOff(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", "1000")
            self.end_headers()
            self.wfile.write(b"too short")

        def log_message(self, *args):
            pass

    server = socketserver.TCPServer(("127.0.0.1", 0), CutOff)
    threading.Thread(target=server.handle_request, daemon=True).start()
    with pytest.raises(OSError, match="cut off after 9 of 1000"):
        files.fetch(f"http://127.0.0.1:{server.server_address[1]}/model.gguf", tmp_path / "model.gguf")
    assert not list(tmp_path.iterdir())


def test_a_name_that_does_not_exist_is_not_reported_as_a_login_problem():
    class Unauthorized(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(401)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = socketserver.TCPServer(("127.0.0.1", 0), Unauthorized)
    threading.Thread(target=server.handle_request, daemon=True).start()
    with pytest.raises(OSError, match="nothing public at .*/someone/typo .*check the spelling"):
        files.fetch_json(f"http://127.0.0.1:{server.server_address[1]}/someone/typo")


def test_unknown_tensor_names_do_not_hide_a_different_model():
    assert weights.judge([0.001, 1.3], unmatched=0, unnamed=1).verdict is weights.Copy.OTHER
    assert weights.judge([0.001], unmatched=1, unnamed=1).verdict is weights.Copy.UNKNOWN
