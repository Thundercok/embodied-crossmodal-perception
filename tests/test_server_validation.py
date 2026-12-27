"""
ECP-19: an empty question is a malformed request (422), not a consent refusal (403).
The FastAPI round-trip runs only when fastapi and its test client are installed.
"""

import importlib.util
import unittest

from ecp.profiles import ImpairmentProfile, MobilityState
from server.app import SceneQueryRequest, scene_request_error, validate_scene_request

HAS_FASTAPI = all(importlib.util.find_spec(m) is not None for m in ("fastapi", "httpx"))


def _req(question: str, consent: bool) -> SceneQueryRequest:
    return SceneQueryRequest(
        question_vi=question,
        profile=ImpairmentProfile.BLIND,
        mobility=MobilityState.STATIONARY,
        user_consented_frame_upload=consent,
        detected_objects=[],
        ocr_snippets=[],
    )


class TestSceneRequestStatus(unittest.TestCase):
    def test_empty_question_is_422_with_or_without_consent(self) -> None:
        for q in ("", "   ", "\n\t"):
            for consent in (True, False):
                status, _ = scene_request_error(_req(q, consent))  # type: ignore[misc]
                self.assertEqual(status, 422)

    def test_missing_consent_is_403(self) -> None:
        problem = scene_request_error(_req("Trước mặt tôi có gì?", False))
        self.assertIsNotNone(problem)
        assert problem is not None
        self.assertEqual(problem[0], 403)

    def test_both_validators_report_the_same_problem(self) -> None:
        for q in ("", "  ", "Có gì?"):
            for consent in (True, False):
                req = _req(q, consent)
                problem = scene_request_error(req)
                message = validate_scene_request(req)
                self.assertEqual(problem[1] if problem else None, message, msg=(q, consent))

    def test_valid_request_passes(self) -> None:
        self.assertIsNone(scene_request_error(_req("Trước mặt tôi có gì?", True)))
        self.assertIsNone(validate_scene_request(_req("Trước mặt tôi có gì?", True)))


@unittest.skipUnless(HAS_FASTAPI, "fastapi/httpx not installed")
class TestSceneEndpointStatus(unittest.TestCase):
    def test_endpoint_status_codes(self) -> None:
        from fastapi.testclient import TestClient

        from server.app import create_fastapi_app

        client = TestClient(create_fastapi_app())
        url = "/v1/scene/prompt-preview"
        self.assertEqual(client.post(url, json={"question_vi": " ", "user_consented_frame_upload": True}).status_code, 422)
        self.assertEqual(client.post(url, json={"question_vi": "Có gì?"}).status_code, 403)
        self.assertEqual(client.post(url, json={"question_vi": "Có gì?", "user_consented_frame_upload": True}).status_code, 200)


if __name__ == "__main__":
    unittest.main()
