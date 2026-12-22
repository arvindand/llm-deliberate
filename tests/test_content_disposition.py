import asyncio
from urllib.parse import unquote

import httpx

from backend import main
from backend.export_utils import content_disposition

UTF8_MARKER = "; filename*=UTF-8''"


def split_header(header: str) -> tuple[str, str]:
    ascii_part, encoded = header.split(UTF8_MARKER)
    return ascii_part, unquote(encoded)


def test_plain_names_keep_ascii_filename_and_utf8_value():
    header = content_disposition("My Experiment", "abc123", "csv")

    assert header == (
        'attachment; filename="My_Experiment_abc123.csv"'
        "; filename*=UTF-8''My_Experiment_abc123.csv"
    )


def test_unicode_names_are_percent_encoded_with_ascii_fallback():
    header = content_disposition("Résumé 日本語", "abc", "json")

    assert header.isascii()
    ascii_part, utf8_name = split_header(header)
    assert ascii_part == 'attachment; filename="Resume_abc.json"'
    assert utf8_name == "Résumé_日本語_abc.json"
    assert "%E6%97%A5%E6%9C%AC%E8%AA%9E" in header


def test_special_characters_cannot_break_or_inject_headers():
    header = content_disposition('a"b;c/d\\e\r\nX-Injected: 1', "id", "csv")

    ascii_part, utf8_name = split_header(header)
    assert "\r" not in header and "\n" not in header
    assert ascii_part.count('"') == 2
    assert "/" not in utf8_name and "\\" not in utf8_name
    assert utf8_name.endswith("_id.csv")


def test_path_traversal_and_bidi_controls_are_neutralised():
    traversal = content_disposition("../../etc/passwd", "id", "csv")
    assert ".." not in traversal and "/" not in split_header(traversal)[1]

    spoofed = content_disposition("report\u202efdp", "id", "csv")
    assert "%E2%80%AE" not in spoofed


def test_empty_unicode_only_and_overlong_names_still_produce_usable_filenames():
    assert 'filename="id1.csv"' in content_disposition("", "id1", "csv")
    assert 'filename="id1.csv"' in content_disposition("日本語", "id1", "csv")
    assert 'filename="export.csv"' in content_disposition("", "", "csv")
    assert content_disposition("bad\ud800name", "id", "csv").isascii()

    long_header = content_disposition("x" * 500, "abc123", "csv")
    assert split_header(long_header)[1].endswith("_abc123.csv")
    assert len(long_header) < 300


def test_experiment_and_question_exports_use_safe_headers(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "DATA_DIR", tmp_path)
    main._load_experiment_cached.cache_clear()
    name = 'Résumé "Q3"; 日本語\r\nX-Injected: 1'

    async def run_flow():
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            experiment_id = (await client.post("/experiments", json={"name": name})).json()["id"]
            question_id = (
                await client.post(
                    f"/experiments/{experiment_id}/questions",
                    json={"text": "Which?", "question_type": "subjective"},
                )
            ).json()["id"]
            base = f"/experiments/{experiment_id}"
            urls = [
                f"{base}/export?format=csv",
                f"{base}/export?format=json",
                f"{base}/export/rankings",
                f"{base}/questions/{question_id}/export?format=csv",
            ]
            return experiment_id, question_id, [await client.get(url) for url in urls]

    experiment_id, question_id, responses = asyncio.run(run_flow())

    assert [response.status_code for response in responses] == [200, 200, 200, 200]
    for response in responses:
        header = response.headers["content-disposition"]
        assert header.isascii()
        assert "\r" not in header and "\n" not in header
        assert "x-injected" not in response.headers
    csv_name, json_name, rankings_name, question_name = (
        split_header(response.headers["content-disposition"])[1] for response in responses
    )
    assert csv_name == f'Résumé_"Q3";_日本語_X-Injected:_1_{experiment_id}.csv'
    assert json_name == csv_name.removesuffix(".csv") + ".json"
    assert rankings_name == csv_name.removesuffix(".csv") + "_rankings.csv"
    assert question_name == f"question_{question_id}.csv"
