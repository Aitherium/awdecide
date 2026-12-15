"""Tests for AwzealDecideBackend (/v1/decide), collision-free option-code LogprobBackend, and adk_card_rows."""
from __future__ import annotations

import json
import math
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

import pytest

from awdecide import AwzealDecideBackend, Ladder, LogprobBackend, Question
from awdecide.decider.build_decider_dataset import adk_card_rows


def test_logprob_option_codes_eliminates_prefix_collisions():
    # Without option codes, first-token "app" would collide across approve_once and approve_all.
    q = Question.choice(["approve_once", "approve_all", "dismiss"])
    prompt_fast = LogprobBackend._prompt("Deploy PR #42", q, option_codes=True, mode="fast")
    assert "A: approve_once" in prompt_fast
    assert "B: approve_all" in prompt_fast
    assert "C: dismiss" in prompt_fast
    assert prompt_fast.startswith("State:\nDeploy PR #42")

    prompt_acc = LogprobBackend._prompt("Deploy PR #42", q, option_codes=True, mode="accurate")
    assert prompt_acc.startswith("Question:")
    assert "State:\nDeploy PR #42" in prompt_acc

    fake_resp = {
        "choices": [{
            "logprobs": {
                "content": [{
                    "top_logprobs": [
                        {"token": "B", "logprob": math.log(0.75)},
                        {"token": "A", "logprob": math.log(0.20)},
                        {"token": "C", "logprob": math.log(0.05)},
                    ]
                }]
            }
        }]
    }
    weights = LogprobBackend.weights_from_response(fake_resp, q, option_codes=True)
    assert weights["approve_all"] == pytest.approx(0.75, rel=1e-5)
    assert weights["approve_once"] == pytest.approx(0.20, rel=1e-5)
    assert weights["dismiss"] == pytest.approx(0.05, rel=1e-5)


def test_awzeal_decide_backend_single_batch_headers_and_abstain():
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8"))
            seen.append((self.path, dict(self.headers), body))
            if self.path == "/v1/decide" and "questions" in body:
                resp = {
                    "object": "decision.batch",
                    "answers": {
                        "route": {"probabilities": {"billing": 0.91, "tech": 0.09}},
                        "urgent": {"probabilities": {"yes": 0.55, "no": 0.45}},
                    },
                }
            elif self.path == "/v1/decide":
                resp = {
                    "object": "decision",
                    "choice": "investigate",
                    "probabilities": {"dismiss": 0.12, "investigate": 0.88},
                }
            else:
                self.send_response(404)
                self.end_headers()
                return
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, fmt, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        backend = AwzealDecideBackend(
            f"http://127.0.0.1:{port}",
            model="aitherzeal-35b",
            mode="accurate",
            temperature=1.25,
            lora=[{"id": 0, "scale": 1.0}],
            priority="critical",
        )
        q = Question.choice(["dismiss", "investigate"], min_confidence=0.8)
        d = Ladder([backend]).decide_one("Service unhealthy", q)
        assert d.decided and d.value == "investigate" and d.probability == pytest.approx(0.88)
        assert d.backend == "awzeal-decide"

        path, hdrs, body = seen[0]
        assert path == "/v1/decide"
        assert hdrs.get("X-Priority") == "critical"
        assert hdrs.get("X-Caller-Priority") == "0"
        assert body["mode"] == "accurate"
        assert body["temperature"] == pytest.approx(1.25)
        assert body["lora"] == [{"id": 0, "scale": 1.0}]

        batch = backend.decide_many(
            "Invoice refund outage",
            {
                "route": Question.choice(["billing", "tech"], min_confidence=0.7),
                "urgent": Question.bool(min_confidence=0.8),
            },
        )
        assert batch["route"].decided and batch["route"].value == "billing"
        # urgent has max prob 0.55 < 0.8 -> fail-closed abstention with evidence preserved
        assert not batch["urgent"].decided and batch["urgent"].value is None
        assert batch["urgent"].probabilities["yes"] == pytest.approx(0.55)
    finally:
        srv.shutdown()
        srv.server_close()


def test_adk_card_rows_harvests_answered_cards_and_skips_credentials(tmp_path):
    (tmp_path / "d-ok01.json").write_text(json.dumps({
        "id": "d-ok01",
        "kind": "decision",
        "status": "answered",
        "summary": "Target stage_rtmp unhealthy after 3 retries",
        "options": [
            {"key": "dismiss", "label": "Dismiss"},
            {"key": "investigate", "label": "Investigate"},
        ],
        "answer": "dismiss",
        "answered_at": 1700000000.0,
    }), encoding="utf-8")
    (tmp_path / "d-cred.json").write_text(json.dumps({
        "id": "d-cred",
        "kind": "credential",
        "status": "answered",
        "summary": "Enter API token",
        "options": [{"key": "ok"}, {"key": "cancel"}],
        "answer": "ok",
    }), encoding="utf-8")
    (tmp_path / "d-open.json").write_text(json.dumps({
        "id": "d-open",
        "kind": "decision",
        "status": "open",
        "summary": "Unanswered",
        "options": [{"key": "a"}, {"key": "b"}],
    }), encoding="utf-8")

    rows = adk_card_rows(tmp_path)
    assert len(rows) == 1
    assert rows[0]["task"] == "choice.adk_card"
    assert rows[0]["label"] == "dismiss"
    assert rows[0]["label_space"] == ["dismiss", "investigate"]
