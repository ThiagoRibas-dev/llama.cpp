#!/usr/bin/env python3
"""Offline end-to-end HTTP/SSE integration tests for llama-server --lookahead-mode reference."""

import argparse
import http.client
import json
import re
import socket
import subprocess
import sys
import time
from typing import Any


def alloc_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ServerProc:
    def __init__(self, binary: str, model: str, extra_args: list[str], n_ctx: int = 256):
        self.port = alloc_port()
        self.cmd = [
            binary,
            "-m", model,
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-c", str(n_ctx),
            "-b", "128",
            "-ub", "128",
            "-t", "2",
            "--metrics",
        ] + extra_args
        self.proc: subprocess.Popen[str] | None = None

    def __enter__(self) -> "ServerProc":
        self.proc = subprocess.Popen(
            self.cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        deadline = time.monotonic() + 45.0
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                out, _ = self.proc.communicate()
                raise RuntimeError(f"llama-server exited early ({self.proc.returncode}):\n{out}")
            try:
                status, _ = self.get("/health", timeout=1.0)
                if status == 200:
                    return self
            except OSError:
                pass
            time.sleep(0.1)
        self.close()
        raise RuntimeError("Timed out waiting for llama-server /health == 200")

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> str:
        if self.proc is None:
            return ""
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                out, _ = self.proc.communicate(timeout=10.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                out, _ = self.proc.communicate()
        else:
            out, _ = self.proc.communicate()
        self.proc = None
        return out

    def get(self, path: str, timeout: float = 15.0) -> tuple[int, str]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            conn.request("GET", path)
            resp = conn.getresponse()
            body = resp.read().decode("utf-8", errors="replace")
            return resp.status, body
        finally:
            conn.close()

    def post_json(self, path: str, payload: dict[str, Any], timeout: float = 90.0) -> tuple[int, dict[str, Any]]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            body = json.dumps(payload).encode("utf-8")
            conn.request("POST", path, body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(raw)
        finally:
            conn.close()

    def post_sse(
        self,
        path: str,
        payload: dict[str, Any],
        cancel_after_chunks: int | None = None,
        timeout: float = 90.0,
    ) -> list[dict[str, Any]]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        events: list[dict[str, Any]] = []
        try:
            body = json.dumps(payload).encode("utf-8")
            conn.request("POST", path, body=body, headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            if resp.status != 200:
                raw = resp.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"SSE request failed with {resp.status}: {raw}")
            while True:
                line_b = resp.readline()
                if not line_b:
                    break
                line = line_b.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[len("data:"):].strip()
                if data_str == "[DONE]":
                    break
                events.append(json.loads(data_str))
                if cancel_after_chunks is not None and len(events) >= cancel_after_chunks:
                    break
            return events
        finally:
            conn.close()


def expect_cli_failure(
    binary: str, model: str, extra_args: list[str], label: str, expected_substr: str | None = None
) -> None:
    port = alloc_port()
    cmd = [
        binary, "-m", model,
        "--host", "127.0.0.1", "--port", str(port),
        "-c", "128", "-b", "128", "-ub", "128", "-t", "2",
    ] + extra_args
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=30)
    if proc.returncode == 0:
        raise AssertionError(f"Expected non-zero exit for {label}, got 0:\n{proc.stdout}")
    if proc.returncode < 0:
        raise AssertionError(f"Process crashed with signal {-proc.returncode} for {label}:\n{proc.stdout}")
    if expected_substr is not None and expected_substr not in proc.stdout:
        raise AssertionError(f"Expected '{expected_substr}' in output for {label}:\n{proc.stdout}")


def parse_metric(metrics_text: str, suffix: str) -> float:
    for line in metrics_text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2 and parts[0].endswith(suffix):
            return float(parts[1])
    raise AssertionError(f"Metric *{suffix} not found in /metrics:\n{metrics_text}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--swa-full", action="store_true")
    ap.add_argument("--swa-window", type=int, default=0)
    args = ap.parse_args()

    swa_args = ["--swa-full"] if args.swa_full else []

    # 1. Invalid CLI startup combinations fail cleanly (non-zero, no signal crash)
    invalid_cli_cases = [
        (["--lookahead-mode", "invalid"] + swa_args, "invalid mode"),
        (["--lookahead-mode", "reference", "--parallel", "2"] + swa_args, "parallel != 1"),
        (["--lookahead-mode", "reference", "--no-kv-unified"] + swa_args, "no-kv-unified"),
        (["--lookahead-mode", "reference", "--context-shift"] + swa_args, "context-shift"),
        (["--lookahead-mode", "reference", "--cache-reuse", "64"] + swa_args, "cache-reuse"),
        (["--lookahead-mode", "reference", "--backend-sampling"] + swa_args, "backend-sampling"),
        (["--lookahead-mode", "reference", "--embedding"] + swa_args, "embedding"),
        (["--lookahead-mode", "reference", "--reranking"] + swa_args, "reranking"),
        (["--lookahead-mode", "reference", "--spec-type", "ngram-simple"] + swa_args, "linear speculative"),
        (["--lookahead-mode", "reference", "-b", "32", "-ub", "32"] + swa_args, "batch < round rows"),
    ]
    for cli_args, label in invalid_cli_cases:
        expect_cli_failure(args.server, args.model, cli_args, label)

    if args.swa_full:
        expect_cli_failure(
            args.server,
            args.model,
            ["--lookahead-mode", "reference"],
            "SWA model without --swa-full",
            expected_substr="requires --swa-full",
        )

    rep_prompt = "alpha beta gamma delta alpha beta gamma delta alpha beta gamma delta alpha beta gamma delta"
    pen_prompt = "Repeat exactly: alpha beta gamma delta alpha beta gamma delta alpha beta gamma delta"
    stop_prompt = rep_prompt
    cap_prompt = "The capital of France is"

    # 2. Collect baseline reference outputs (lookahead off, parallel 1)
    with ServerProc(args.server, args.model, ["-np", "1"] + swa_args, n_ctx=256) as base:
        st, base_rep = base.post_json("/completion", {
            "prompt": rep_prompt, "n_predict": 32, "temperature": 0.0, "top_k": 1, "seed": 42,
            "return_tokens": True, "cache_prompt": False
        })
        assert st == 200, base_rep

        st, base_pen = base.post_json("/completion", {
            "prompt": pen_prompt, "n_predict": 24, "temperature": 0.0, "top_k": 1, "seed": 42,
            "repeat_penalty": 1.15, "repeat_last_n": 32,
            "frequency_penalty": 0.1, "presence_penalty": 0.1,
            "return_tokens": True, "cache_prompt": False
        })
        assert st == 200, base_pen

        banned_tok = base_rep["tokens"][2]
        st, base_bias = base.post_json("/completion", {
            "prompt": rep_prompt, "n_predict": 24, "temperature": 0.0, "top_k": 1, "seed": 42,
            "logit_bias": [[banned_tok, -100.0]],
            "return_tokens": True, "cache_prompt": False
        })
        assert st == 200 and banned_tok not in base_bias["tokens"], base_bias

        stop_word = "gamma delta"
        if stop_word not in base_rep["content"]:
            m = re.search(r"[A-Za-z0-9:]{6,12}", base_rep["content"][2:])
            assert m is not None, base_rep["content"]
            stop_word = m.group(0)

        st, base_stop = base.post_json("/completion", {
            "prompt": stop_prompt, "n_predict": 24, "temperature": 0.0, "top_k": 1, "seed": 42,
            "stop": [stop_word], "cache_prompt": False
        })
        assert st == 200, base_stop

        st, base_limit = base.post_json("/completion", {
            "prompt": cap_prompt, "n_predict": 9, "temperature": 0.0, "top_k": 1, "seed": 42,
            "cache_prompt": False
        })
        assert st == 200, base_limit

        st, base_grammar = base.post_json("/completion", {
            "prompt": cap_prompt, "n_predict": 16, "temperature": 0.0, "top_k": 1, "seed": 42,
            "grammar": 'root ::= " Paris."', "cache_prompt": False
        })
        assert st == 200, base_grammar

        st, base_chat = base.post_json("/v1/chat/completions", {
            "messages": [{"role": "user", "content": "Say hello in three words."}],
            "max_tokens": 16, "temperature": 0.0, "top_k": 1, "seed": 42
        })
        assert st == 200, base_chat

        base_rep_sse_events = base.post_sse("/completion", {
            "prompt": rep_prompt, "n_predict": 32, "temperature": 0.0, "top_k": 1, "seed": 42,
            "stream": True, "cache_prompt": False
        })
        base_rep_sse_text = "".join(ev.get("content", "") for ev in base_rep_sse_events)

        base_stop_sse_events = base.post_sse("/completion", {
            "prompt": stop_prompt, "n_predict": 24, "temperature": 0.0, "top_k": 1, "seed": 42,
            "stop": [stop_word], "stream": True, "cache_prompt": False
        })
        base_stop_sse_text = "".join(ev.get("content", "") for ev in base_stop_sse_events)

        base_chat_sse_events = base.post_sse("/v1/chat/completions", {
            "messages": [{"role": "user", "content": "Say hello in three words."}],
            "max_tokens": 16, "temperature": 0.0, "top_k": 1, "seed": 42, "stream": True
        })
        base_chat_sse_content = "".join(
            (ev["choices"][0]["delta"].get("content") or "")
            for ev in base_chat_sse_events if ev.get("choices")
        )
        base_chat_sse_reasoning = "".join(
            (ev["choices"][0]["delta"].get("reasoning_content") or "")
            for ev in base_chat_sse_events if ev.get("choices")
        )

    # 3. Default reference parameters (W=15, J=5, G=15): verify /props, parity, penalties, logit_bias, acceptance, and /metrics
    with ServerProc(args.server, args.model, ["--lookahead-mode", "reference"] + swa_args, n_ctx=256) as la_default:
        st, props_raw = la_default.get("/props")
        assert st == 200, props_raw
        props = json.loads(props_raw)
        assert props["total_slots"] == 1, props

        st, la_rep_def = la_default.post_json("/completion", {
            "prompt": rep_prompt, "n_predict": 32, "temperature": 0.0, "top_k": 1, "seed": 42,
            "return_tokens": True, "cache_prompt": False
        })
        assert st == 200, la_rep_def
        assert la_rep_def["tokens"] == base_rep["tokens"], (la_rep_def["tokens"], base_rep["tokens"])
        assert la_rep_def["content"] == base_rep["content"], (la_rep_def["content"], base_rep["content"])
        assert la_rep_def["timings"]["draft_n"] > 0, la_rep_def["timings"]
        assert la_rep_def["timings"]["draft_n_accepted"] > 0, la_rep_def["timings"]

        st, la_pen_def = la_default.post_json("/completion", {
            "prompt": pen_prompt, "n_predict": 24, "temperature": 0.0, "top_k": 1, "seed": 42,
            "repeat_penalty": 1.15, "repeat_last_n": 32,
            "frequency_penalty": 0.1, "presence_penalty": 0.1,
            "return_tokens": True, "cache_prompt": False
        })
        assert st == 200, la_pen_def
        assert la_pen_def["tokens"] == base_pen["tokens"], (la_pen_def["tokens"], base_pen["tokens"])
        assert la_pen_def["timings"]["draft_n_accepted"] > 0, la_pen_def["timings"]

        st, la_bias_def = la_default.post_json("/completion", {
            "prompt": rep_prompt, "n_predict": 24, "temperature": 0.0, "top_k": 1, "seed": 42,
            "logit_bias": [[banned_tok, -100.0]],
            "return_tokens": True, "cache_prompt": False
        })
        assert st == 200, la_bias_def
        assert la_bias_def["tokens"] == base_bias["tokens"], (la_bias_def["tokens"], base_bias["tokens"])
        assert banned_tok not in la_bias_def["tokens"]
        assert la_bias_def["timings"]["draft_n_accepted"] > 0, la_bias_def["timings"]

        st, metrics_raw = la_default.get("/metrics")
        assert st == 200, metrics_raw
        assert parse_metric(metrics_raw, "spec_decode_num_draft_tokens_total") > 0
        assert parse_metric(metrics_raw, "spec_decode_num_accepted_tokens_total") > 0
        assert parse_metric(metrics_raw, "spec_decode_num_drafts_total") > 0

    # 4. Full endpoint/stop/stream/cancel/fallback matrix on compact lookahead config (W=4, J=4, G=4)
    la_compact_args = [
        "--lookahead-mode", "reference",
        "--lookahead-window", "4",
        "--lookahead-ngram-size", "4",
        "--lookahead-ngram-pool", "4",
    ] + swa_args
    with ServerProc(args.server, args.model, la_compact_args, n_ctx=256) as la:
        # 4a. Non-streaming & SSE streaming parity on repetitive prompt
        st, rep_json = la.post_json("/completion", {
            "prompt": rep_prompt, "n_predict": 32, "temperature": 0.0, "top_k": 1, "seed": 42
        })
        assert st == 200 and rep_json["content"] == base_rep["content"]
        assert rep_json["timings"]["draft_n_accepted"] > 0, rep_json["timings"]

        sse_events = la.post_sse("/completion", {
            "prompt": rep_prompt, "n_predict": 32, "temperature": 0.0, "top_k": 1, "seed": 42,
            "stream": True, "cache_prompt": False
        })
        sse_text = "".join(ev.get("content", "") for ev in sse_events)
        assert sse_text == base_rep_sse_text, (sse_text, base_rep_sse_text)

        # 4b. Multi-token stop word parity (non-streaming + SSE streaming, zero leaked suffix)
        st, stop_json = la.post_json("/completion", {
            "prompt": stop_prompt, "n_predict": 24, "temperature": 0.0, "top_k": 1, "seed": 42,
            "stop": [stop_word], "cache_prompt": False
        })
        assert st == 200 and stop_json["content"] == base_stop["content"], (stop_json, base_stop)
        assert stop_word not in stop_json["content"]
        assert stop_json.get("stopping_word") == stop_word, stop_json

        stop_sse = la.post_sse("/completion", {
            "prompt": stop_prompt, "n_predict": 24, "temperature": 0.0, "top_k": 1, "seed": 42,
            "stop": [stop_word], "stream": True, "cache_prompt": False
        })
        stop_sse_text = "".join(ev.get("content", "") for ev in stop_sse)
        assert stop_sse_text == base_stop_sse_text, (stop_sse_text, base_stop_sse_text)

        # 4c. Exact n_predict cap
        st, lim_json = la.post_json("/completion", {
            "prompt": cap_prompt, "n_predict": 9, "temperature": 0.0, "top_k": 1, "seed": 42,
            "cache_prompt": False
        })
        assert st == 200 and lim_json["content"] == base_limit["content"]
        assert lim_json["tokens_predicted"] == 9 and lim_json["stop_type"] == "limit", lim_json

        # 4d. Grammar-constrained EOG stop
        st, gram_json = la.post_json("/completion", {
            "prompt": cap_prompt, "n_predict": 16, "temperature": 0.0, "top_k": 1, "seed": 42,
            "grammar": 'root ::= " Paris."', "cache_prompt": False
        })
        assert st == 200 and gram_json["content"] == base_grammar["content"] == " Paris.", gram_json

        # 4e. /v1/chat/completions non-streaming + SSE streaming parity
        st, chat_json = la.post_json("/v1/chat/completions", {
            "messages": [{"role": "user", "content": "Say hello in three words."}],
            "max_tokens": 16, "temperature": 0.0, "top_k": 1, "seed": 42
        })
        assert st == 200, chat_json
        assert chat_json["choices"][0]["message"] == base_chat["choices"][0]["message"], (chat_json, base_chat)

        chat_sse = la.post_sse("/v1/chat/completions", {
            "messages": [{"role": "user", "content": "Say hello in three words."}],
            "max_tokens": 16, "temperature": 0.0, "top_k": 1, "seed": 42, "stream": True
        })
        chat_sse_content = "".join(
            (ev["choices"][0]["delta"].get("content") or "")
            for ev in chat_sse if ev.get("choices")
        )
        chat_sse_reasoning = "".join(
            (ev["choices"][0]["delta"].get("reasoning_content") or "")
            for ev in chat_sse if ev.get("choices")
        )
        assert chat_sse_content == base_chat_sse_content, (chat_sse_content, base_chat_sse_content)
        assert chat_sse_reasoning == base_chat_sse_reasoning, (chat_sse_reasoning, base_chat_sse_reasoning)

        # 4f. n_probs > 0, non-greedy, & backend_sampling per-request fallbacks, then clean resumption of lookahead
        st, probs_fb = la.post_json("/completion", {
            "prompt": cap_prompt, "n_predict": 8, "temperature": 0.0, "top_k": 1, "seed": 42,
            "n_probs": 3, "cache_prompt": False
        })
        assert st == 200 and probs_fb["timings"].get("draft_n", 0) == 0, probs_fb
        assert probs_fb["tokens_predicted"] == 8, probs_fb
        assert 1 <= len(probs_fb.get("completion_probabilities", [])) <= 8, probs_fb
        assert all(len(entry.get("top_logprobs", [])) == 3 for entry in probs_fb["completion_probabilities"])

        st, nongreedy = la.post_json("/completion", {
            "prompt": cap_prompt, "n_predict": 8, "temperature": 0.8, "top_k": 20, "seed": 42,
            "cache_prompt": False
        })
        assert st == 200 and nongreedy["timings"].get("draft_n", 0) == 0, nongreedy

        st, backend_smpl = la.post_json("/completion", {
            "prompt": cap_prompt, "n_predict": 8, "temperature": 0.0, "top_k": 1, "seed": 42,
            "backend_sampling": True, "cache_prompt": False
        })
        assert st == 200 and backend_smpl["timings"].get("draft_n", 0) == 0, backend_smpl

        # 4g. Mid-stream client cancel/disconnect, followed by healthy recovery & parity
        partial = la.post_sse("/completion", {
            "prompt": rep_prompt, "n_predict": 64, "temperature": 0.0, "top_k": 1, "seed": 42,
            "stream": True, "cache_prompt": False
        }, cancel_after_chunks=2)
        assert len(partial) == 2
        time.sleep(0.2)
        st, _ = la.get("/health")
        assert st == 200

        st, post_cancel = la.post_json("/completion", {
            "prompt": rep_prompt, "n_predict": 32, "temperature": 0.0, "top_k": 1, "seed": 42,
            "cache_prompt": False
        })
        assert st == 200 and post_cancel["content"] == base_rep["content"]
        assert post_cancel["timings"]["draft_n_accepted"] > 0

    # 5. Near-n_ctx graceful capacity fallback (pos + J - 1 >= n_ctx falls back to 1-token decode without error)
    with ServerProc(args.server, args.model, ["-np", "1"] + swa_args, n_ctx=48) as base_tight:
        st, tight_base = base_tight.post_json("/completion", {
            "prompt": rep_prompt, "n_predict": 64, "temperature": 0.0, "top_k": 1, "seed": 42
        })
        assert st == 200, tight_base

    with ServerProc(args.server, args.model, la_compact_args, n_ctx=48) as la_tight:
        st, tight_la = la_tight.post_json("/completion", {
            "prompt": rep_prompt, "n_predict": 64, "temperature": 0.0, "top_k": 1, "seed": 42
        })
        assert st == 200, tight_la
        assert tight_la["content"] == tight_base["content"], (tight_la["content"], tight_base["content"])
        st, _ = la_tight.get("/health")
        assert st == 200

    # 6. Optional post-SWA-window (pos > n_swa) + sequential prefix-reuse greedy parity
    if args.swa_window > 0:
        swa_ctx = args.swa_window + 256
        past_prefix = "alpha beta gamma delta " * ((args.swa_window // 4) + 8)
        past_prompt_a = past_prefix + "alpha beta gamma delta"
        past_prompt_b = past_prefix + "gamma delta alpha beta"
        with ServerProc(args.server, args.model, ["-np", "1"] + swa_args, n_ctx=swa_ctx) as base_swa:
            st, base_a = base_swa.post_json("/completion", {
                "prompt": past_prompt_a, "n_predict": 32, "temperature": 0.0, "top_k": 1, "seed": 42,
                "return_tokens": True, "cache_prompt": True
            })
            assert st == 200 and base_a["tokens_evaluated"] > args.swa_window, base_a
            st, base_b = base_swa.post_json("/completion", {
                "prompt": past_prompt_b, "n_predict": 32, "temperature": 0.0, "top_k": 1, "seed": 42,
                "return_tokens": True, "cache_prompt": True
            })
            assert st == 200, base_b

        with ServerProc(args.server, args.model, la_compact_args, n_ctx=swa_ctx) as la_swa:
            st, la_a = la_swa.post_json("/completion", {
                "prompt": past_prompt_a, "n_predict": 32, "temperature": 0.0, "top_k": 1, "seed": 42,
                "return_tokens": True, "cache_prompt": True
            })
            assert st == 200, la_a
            assert la_a["tokens"] == base_a["tokens"], (la_a["tokens"], base_a["tokens"])
            assert la_a["timings"].get("draft_n_accepted", 0) > 0, la_a["timings"]

            st, la_b = la_swa.post_json("/completion", {
                "prompt": past_prompt_b, "n_predict": 32, "temperature": 0.0, "top_k": 1, "seed": 42,
                "return_tokens": True, "cache_prompt": True
            })
            assert st == 200, la_b
            assert la_b["tokens"] == base_b["tokens"], (la_b["tokens"], base_b["tokens"])
            assert la_b["tokens_cached"] > args.swa_window, la_b
            assert la_b["timings"].get("draft_n_accepted", 0) > 0, la_b["timings"]

    print("llama-server lookahead HTTP/SSE integration tests passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
