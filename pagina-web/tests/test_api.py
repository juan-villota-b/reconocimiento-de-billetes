"""API contract: pages, metadata, NDJSON pipeline and artefacts."""
from __future__ import annotations

import asyncio
import json

import httpx

from app.main import app


def run(coro):
    return asyncio.run(coro)


async def client() -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=app)
    return httpx.AsyncClient(transport=transport, base_url="http://test")


def parse_ndjson(text: str) -> list[dict]:
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def test_health_and_meta():
    async def scenario():
        async with await client() as http:
            health = await http.get("/health")
            assert health.status_code == 200
            payload = health.json()
            assert payload["status"] == "ok"
            assert payload["default_model"] in {"fp32", "int8", "int8_384"}
            meta = await http.get("/api/meta")
            assert meta.status_code == 200
            data = meta.json()
            assert len(data["classes"]) == 6
            assert set(data["models"]) == {"fp32", "int8", "int8_384"}
            assert data["models"]["int8_384"]["input"]["shape"] == [1, 3, 384, 384]
            assert data["samples"][0]["short"]
            assert data["limits"]["max_upload_bytes"] == 8 * 1024 * 1024
            assert "default-src 'self'" in meta.headers["content-security-policy"]

    run(scenario())


def test_analyze_int8_384_uses_384_and_3024_anchors():
    async def scenario():
        async with await client() as http:
            response = await http.post(
                "/api/analyze?sample=dos-billetes&threads=4&features=0"
                "&model=int8_384"
            )
            assert response.status_code == 200
            events = parse_ndjson(response.text)
            stages = {
                event["id"]: event["data"]
                for event in events
                if event["event"] == "stage"
            }
            assert stages["letterbox"]["canvas"] == [384, 384]
            assert stages["tensor"]["shape"] == [1, 3, 384, 384]
            assert stages["inference"]["shape"] == [1, 10, 3024]
            assert stages["candidates"]["anchors"] == 3024
            assert [item["grid"] for item in stages["nms"]["grid"]["scales"]] == [
                48,
                24,
                12,
            ]
            result = stages["result"]
            assert len(result["detections"]) == 2
            assert result["total_cop"] == 105_000
            done = next(event for event in events if event["event"] == "done")["data"]
            assert done["inference_ms"] > 0

    run(scenario())


def test_analyze_streams_all_stages_and_artifacts():
    async def scenario():
        async with await client() as http:
            response = await http.post("/api/analyze?sample=dos-billetes&threads=4")
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("application/x-ndjson")
            events = parse_ndjson(response.text)
            assert events[0]["event"] == "hello"
            stages = [event for event in events if event["event"] == "stage"]
            ids = [event["id"] for event in stages]
            assert ids == [
                "receive",
                "decode",
                "letterbox",
                "tensor",
                "features",
                "session",
                "inference",
                "candidates",
                "nms",
                "project",
                "result",
                "system",
            ]
            features = next(event for event in stages if event["id"] == "features")["data"]
            assert features["enabled"] is True
            assert len(features["stages"]) == 4
            assert features["stages"][0]["artifact"].startswith("api/run/")
            result = next(event for event in stages if event["id"] == "result")["data"]
            assert len(result["detections"]) == 2
            assert result["total_cop"] == 105_000
            done = next(event for event in events if event["event"] == "done")["data"]
            assert done["inference_ms"] > 0
            assert done["probe_ms"] > 0
            assert done["total_ms"] >= done["model_ms"]
            run_id = events[0]["data"]["run_id"]
            artifact = await http.get(f"/api/run/{run_id}/annotated.jpg")
            assert artifact.status_code == 200
            assert artifact.headers["content-type"] == "image/jpeg"
            assert artifact.content[:2] == b"\xff\xd8"
            feature_artifact = await http.get(f"/api/run/{run_id}/features-conv0.jpg")
            assert feature_artifact.status_code == 200
            assert feature_artifact.headers["content-type"] == "image/jpeg"
            assert feature_artifact.content[:2] == b"\xff\xd8"

    run(scenario())


def test_features_can_be_disabled():
    async def scenario():
        async with await client() as http:
            response = await http.post(
                "/api/analyze?sample=dos-billetes&threads=4&features=0"
            )
            events = parse_ndjson(response.text)
            features = next(
                event
                for event in events
                if event["event"] == "stage" and event["id"] == "features"
            )["data"]
            assert features["enabled"] is False
            assert features["stages"] == []
            done = next(event for event in events if event["event"] == "done")["data"]
            assert done["probe_ms"] == 0
            result = next(
                event
                for event in events
                if event["event"] == "stage" and event["id"] == "result"
            )["data"]
            assert result["total_cop"] == 105_000

    run(scenario())


def test_bad_image_reports_a_decode_error_event():
    async def scenario():
        async with await client() as http:
            response = await http.post(
                "/api/analyze",
                content=b"not an image",
                headers={"content-type": "image/jpeg"},
            )
            assert response.status_code == 200
            events = parse_ndjson(response.text)
            error = next(event for event in events if event["event"] == "error")
            assert error["stage"] == "decode"
            assert error["status"] == 415

    run(scenario())


def test_missing_sample_and_artifact():
    async def scenario():
        async with await client() as http:
            sample = await http.get("/api/samples/nope.jpg")
            assert sample.status_code == 404
            artifact = await http.get("/api/run/aaaaaaaa/annotated.jpg")
            assert artifact.status_code == 404
            traversal = await http.get("/api/run/../../etc/passwd")
            assert traversal.status_code in {404, 405}

    run(scenario())


def test_pages_and_static_files():
    async def scenario():
        async with await client() as http:
            index = await http.get("/")
            assert index.status_code == 200
            assert "laboratorio de modelos" in index.text
            model = await http.get("/modelo")
            assert model.status_code == 200
            assert "Qué hay adentro" in model.text
            anatomy = await http.get("/anatomia")
            assert anatomy.status_code == 200
            assert "Anatomía" in anatomy.text
            weights = await http.get("/static/anatomia/anatomia.json")
            assert weights.status_code == 200
            assert "first_conv" in weights.text
            css = await http.get("/static/app.css")
            assert css.status_code == 200
            assert "text/css" in css.headers["content-type"]
            font = await http.get("/static/fonts/plex-sans-400.woff2")
            assert font.status_code == 200

    run(scenario())
