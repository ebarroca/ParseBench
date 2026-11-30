import base64
import json
import sqlite3
from contextlib import closing
from io import BytesIO

import httpx
import pytest
from PIL import Image
from pydantic import ValidationError

from parse_bench.evaluation import blind_panel as panel
from parse_bench.evaluation import judge
from parse_bench.evaluation.blind_panel import NEON, OPUS, SOL, Ballot


def ballot(a, b, assessable=True):
    return Ballot(score_a=a, score_b=b, assessable=assessable, evidence="The Yes arrow leads to Ship.")


@pytest.mark.parametrize(
    "opus,sol,neon,expected,stage",
    [
        ((90, 80), (91, 80), None, "first", "primary"),
        ((80, 90), (80, 91), None, "second", "primary"),
        ((90, 90), (70, 70), None, "tie", "primary"),
        ((90, 80), (80, 90), (90, 90), "tie", "tiebreak"),
        ((90, 80), (99, 60), (80, 90), "second", "tiebreak"),
        ((90, 80), (100, 80), None, "first", "primary"),
    ],
)
def test_consensus_and_distance(opus, sol, neon, expected, stage):
    calls = []

    def vote(model, swapped):
        calls.append((model, swapped))
        scores = {OPUS: opus, SOL: sol, NEON: neon}[model]
        return ballot(*(scores[::-1] if swapped else scores))

    assert panel.decide(vote, True, 10) == (expected, stage)
    assert calls == [(OPUS, True), (OPUS, False), (SOL, False), (SOL, True)] + (
        [(NEON, True), (NEON, False)] if neon else []
    )


def test_position_bias_or_unreadable_image_can_remain_unresolved():
    assert panel.decide(lambda *_: ballot(90, 80), False, 10) == ("unresolved", "tiebreak")
    assert panel.decide(lambda *_: ballot(80, 80, False), False, 10) == ("unresolved", "tiebreak")


@pytest.fixture
def page(tmp_path):
    image = tmp_path / "page.png"
    Image.new("RGB", (30, 40), "orange").save(image)
    return image


@pytest.mark.parametrize("model", [OPUS, SOL, NEON])
def test_sdk_request_carries_source_pixels_and_only_anonymous_candidates(model, page, monkeypatch):
    from anthropic import Anthropic
    from google import genai
    from google.genai import types
    from openai import OpenAI

    image = judge.page_image(page)
    raw = ballot(92, 78).model_dump_json()

    def handle(request):
        body = json.loads(request.content)
        if model == OPUS:
            content = body["messages"][0]["content"]
            encoded, text = content[0]["source"]["data"], content[1]["text"]
            assert content[0]["source"]["media_type"] == "image/png"
            assert body["system"] == panel.RUBRIC
            reply = {
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [{"type": "text", "text": raw}],
                "usage": {"input_tokens": 25, "output_tokens": 25},
                "stop_reason": "end_turn",
                "stop_sequence": None,
            }
        elif model == SOL:
            content = body["input"][0]["content"]
            prefix, encoded = content[0]["image_url"].split(",", 1)
            assert prefix == "data:image/png;base64" and body["instructions"] == panel.RUBRIC
            text = content[1]["text"]
            reply = {
                "id": "resp_test",
                "object": "response",
                "model": model,
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "id": "msg",
                        "content": [{"type": "output_text", "text": raw, "annotations": []}],
                    }
                ],
            }
        else:
            content = body["contents"][0]["parts"]
            encoded, text = content[0]["inlineData"]["data"], content[1]["text"]
            assert content[0]["inlineData"]["mimeType"] == "image/png"
            assert body["systemInstruction"]["parts"][0]["text"] == panel.RUBRIC
            reply = {"candidates": [{"content": {"role": "model", "parts": [{"text": raw}]}, "finishReason": "STOP"}]}
        assert base64.b64decode(encoded, altchars=b"-_", validate=True) == image
        assert json.loads(text) == {"A": "One parse", "B": "Another parse"}
        return httpx.Response(200, json=reply)

    with httpx.Client(transport=httpx.MockTransport(handle)) as http:
        if model == SOL:
            client = OpenAI(api_key="offline", http_client=http)
        elif model == OPUS:
            client = Anthropic(api_key="offline", http_client=http)
        else:
            client = genai.Client(api_key="offline", http_options=types.HttpOptions(httpx_client=http))
        monkeypatch.setattr(panel, "_client", lambda _: client)
        assert panel.request_ballot(model, image, "One parse", "Another parse") == ballot(92, 78)


@pytest.mark.parametrize("raw", ["{}", '{"score_a":101,"score_b":80,"assessable":true,"evidence":"x"}'])
def test_invalid_ballot_is_an_error(raw):
    with pytest.raises(ValidationError):
        Ballot.model_validate_json(raw)


def test_render_pdf_and_refuse_multiple_pages(tmp_path):
    doc = tmp_path / "source.pdf"
    page = Image.new("RGB", (45, 65), "red")
    page.save(doc)
    with Image.open(BytesIO(judge.page_image(doc))) as rendered:
        assert rendered.height > rendered.width and rendered.getpixel((10, 10))[0] > 240
    page.save(doc, save_all=True, append_images=[page])
    with pytest.raises(ValueError, match="single-page"):
        judge.page_image(doc)


def test_real_entry_point_resume_and_input_validation(page, tmp_path, monkeypatch, capsys):
    from parse_bench.cli import BenchCLI

    def file(name, rows):
        path = tmp_path / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return str(path)

    key = "headings/example"
    manifest = file("headings.jsonl", [{"id": key, "document": page.name}])

    def entry(text):
        return {
            "request": {"example_id": key},
            "pipeline_name": "Secret provider",
            "raw_output": {"metadata": "private"},
            "output": {"task_type": "parse", "markdown": text},
        }

    left, right = file("one.jsonl", [entry("First text")]), file("two.jsonl", [entry("Second text")])
    report = tmp_path / "run.sqlite"
    calls = []
    fail = True

    def fake(model, png, a, b):
        assert png == judge.page_image(page)
        assert {a, b} == {"First text", "Second text"}
        calls.append(model)
        if model == SOL and fail:
            raise ValueError("Provider unavailable")
        return ballot(80, 80)

    monkeypatch.setattr(judge, "request_ballot", fake)
    cli = BenchCLI()
    cli.judge(manifest, left, right, str(report), dry_run=True)
    assert not calls and not report.exists() and '"ready": 1' in capsys.readouterr().out
    with pytest.raises(RuntimeError, match="Provider unavailable"):
        cli.judge(manifest, left, right, str(report))
    fail = False
    cli.judge(manifest, left, right, str(report))
    cli.judge(manifest, left, right, str(report))
    assert calls == [OPUS, OPUS, SOL, SOL, SOL]
    with closing(sqlite3.connect(report)) as db:
        assert db.execute("SELECT outcome, stage FROM decisions").fetchone() == ("tie", "primary")
        assert db.execute("SELECT count(*) FROM ballots").fetchone() == (4,)
    with pytest.raises(ValueError, match="different inputs"):
        cli.judge(manifest, right, left, str(report))
    empty = file("missing.jsonl", [])
    cli.judge(manifest, empty, right, dry_run=True)
    assert '"missing_first": 1' in capsys.readouterr().out
    page.unlink()
    with pytest.raises(RuntimeError, match="Could not judge"):
        cli.judge(manifest, left, right, str(report))
    assert len(calls) == 5
