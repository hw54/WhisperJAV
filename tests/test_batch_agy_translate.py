from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from whisperjav.batch.agy_translate import (
    AgyQuota,
    AgyQuotaExhaustedError,
    DEFAULT_BATCH_SIZE,
    align_model_effort,
    discover_translation_targets,
    estimate_nominal_api_cost,
    parse_agy_usage_output,
    parse_pipe_translations,
    run_agy_batch,
    translate_movie_with_agy,
)
from whisperjav.batch.story_polish import clean_leaked_context_tags_in_srt


SAMPLE_USAGE_WITH_ANSI = (
    "\r\x1b[2K⠋ Fetching usage...\r\x1b[2K⠙ Fetching usage...\r"
    "Quota:\n"
    "Gemini Models          Weekly Limit Remaining     96%   2026-12-12 10:01 CST\n"
    "Gemini Models          Five Hour Limit Remaining  86%   2026-12-05 15:01 CST\n"
    "Claude and GPT models  Weekly Limit Remaining     100%  2026-12-11 22:30 CST\n"
    "Claude and GPT models  Five Hour Limit Remaining  100%  1970-01-01 08:00 CST\n"
)


def test_parse_agy_usage_output_strips_ansi_and_checks_limits():
    q = parse_agy_usage_output(SAMPLE_USAGE_WITH_ANSI)
    assert q.gemini_weekly_pct == 96
    assert q.gemini_five_hour_pct == 86
    assert q.gemini_five_hour_reset == "2026-12-05 15:01 CST"
    assert q.claude_five_hour_pct == 100
    assert q.check_limits("gemini-4-hydrogen-low", min_five_hour_pct=5) is None

    low_q = AgyQuota(
        gemini_weekly_pct=80,
        gemini_five_hour_pct=5,
        gemini_five_hour_reset="2026-12-05 15:01 CST",
    )
    msg = low_q.check_limits("gemini-4-hydrogen-low", min_five_hour_pct=5)
    assert msg is not None
    assert "5小时限额" in msg
    assert "2026-12-05 15:01 CST" in msg


def test_parse_pipe_translations_and_speaker_turns():
    raw = """```text
1|早上好
#2｜好舒服
3|- 啊，好喝… // - 你喝太多了吧。
4|- 要吃饭吗？
- 发短信说过不吃了。
999|out of range
```"""
    parsed = parse_pipe_translations(raw, {1, 2, 3, 4})
    assert parsed == {
        1: "早上好",
        2: "好舒服",
        3: "- 啊，好喝…\n- 你喝太多了吧。",
        4: "- 要吃饭吗？\n- 发短信说过不吃了。",
    }


def test_cjk_punctuation_stray_space_cleanup(tmp_path: Path):
    srt = tmp_path / "sample.srt"
    srt.write_text(
        "1\n00:00:01,000 --> 00:00:03,000\n老板也是博多人…… 会做正宗博多菜。\n\n"
        "2\n00:00:04,000 --> 00:00:06,000\n- 啊，好喝…\n- 你喝太多了吧。\n\n"
        "3\n00:00:07,000 --> 00:00:09,000\n我这边先走了。【别听：那我先走了】\n",
        encoding="utf-8",
    )
    clean_leaked_context_tags_in_srt(srt, wrap_long_lines=False)
    txt = srt.read_text(encoding="utf-8")
    assert "博多人……会做正宗博多菜。" in txt
    assert "- 啊，好喝…\n- 你喝太多了吧。" in txt
    assert "我这边先走了。" in txt
    assert "别听" not in txt


def test_estimate_nominal_api_cost():
    c = estimate_nominal_api_cost(
        "gemini-4-hydrogen-low",
        uncached_input_tokens=16_000,
        cache_read_tokens=120_000,
        output_tokens=10_000,
    )
    assert c["nominal_usd"] == pytest.approx(0.135, abs=1e-4)
    assert c["nominal_cny"] == pytest.approx(0.972, abs=1e-3)
    assert DEFAULT_BATCH_SIZE >= 60
    assert align_model_effort("gemini-4-hydrogen-low", "medium") == "gemini-4-hydrogen-medium"
    assert align_model_effort("gemini-4-hydrogen-medium", "low") == "gemini-4-hydrogen-low"


def test_discover_prefers_dual_asr_over_ja_srt(tmp_path: Path):
    d = tmp_path / "MOVIE-001"
    d.mkdir()
    (d / "MOVIE-001.ja.pass1.srt").write_text("1\n00:00:01,000 --> 00:00:03,000\nこんにちは\n", encoding="utf-8")
    (d / "MOVIE-001.dual_asr.json").write_text('{"schema_version": 1, "items": []}', encoding="utf-8")

    d2 = tmp_path / "MOVIE-002"
    d2.mkdir()
    (d2 / "MOVIE-002.ja.pass1.srt").write_text("1\n00:00:01,000 --> 00:00:03,000\nおはよう\n", encoding="utf-8")

    targets = discover_translation_targets([tmp_path])
    assert len(targets) == 2
    by_stem = {t.video_stem: t for t in targets}
    assert by_stem["MOVIE-001"].source_kind == "dual_asr"
    assert by_stem["MOVIE-001"].dual_asr_path is not None
    assert by_stem["MOVIE-002"].source_kind == "single_asr"
    assert by_stem["MOVIE-002"].dual_asr_path is None


def test_translate_movie_pipe_protocol_quota_stop_and_resume(tmp_path: Path):
    dual = tmp_path / "TEST-001.dual_asr.json"
    dual.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "items": [
                    {"no": 1, "ts": "00:00:01,000 --> 00:00:03,000", "asr1": "おはよう", "asr2": "おはよう", "cer": 0.0, "dist": 0},
                    {"no": 2, "ts": "00:00:04,000 --> 00:00:06,000", "asr1": "気持ちいい", "asr2": "気持ちいいよ", "cer": 0.2, "dist": 2},
                    {"no": 3, "ts": "00:01:30,000 --> 00:01:32,000", "asr1": "行くよ", "asr2": "いくよ", "cer": 0.0, "dist": 0},
                    {"no": 4, "ts": "00:01:34,000 --> 00:01:36,000", "asr1": "やめて", "asr2": "やめて", "cer": 0.0, "dist": 0},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    targets = discover_translation_targets([dual])
    tgt = targets[0]

    calls: list[list[str]] = []

    def fake_invoke_fail_batch2(cmd, *, cwd, timeout=300.0):
        calls.append(list(cmd))
        # Must NOT pass --json-schema and MUST pass zero-tool custom agent
        assert "--json-schema" not in cmd
        assert "--agent" in cmd
        assert "subtitle-translator" in cmd
        agent_md = cwd / ".agents" / "agents" / "subtitle-translator" / "agent.md"
        assert agent_md.is_file()
        assert "tools: []" in agent_md.read_text(encoding="utf-8")
        assert not (cwd / "AGENTS.md").exists()
        if len(calls) == 1:
            payload = {
                "status": "SUCCESS",
                "conversation_id": "conv-abc-123",
                "response": "1|早上好\n2|好舒服…… 【別聴: 気持ちいいよ】\n",
                "usage": {
                    "input_tokens": 12000,
                    "cache_read_tokens": 0,
                    "output_tokens": 60,
                    "thinking_tokens": 0,
                },
            }
            return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="Error 429: Five hour quota limit reached")

    ok_quota = AgyQuota(gemini_weekly_pct=90, gemini_five_hour_pct=50)
    with pytest.raises(AgyQuotaExhaustedError):
        translate_movie_with_agy(
            tgt,
            batch_size=2,
            quota_fn=lambda: ok_quota,
            invoke_fn=fake_invoke_fail_batch2,
            log_fn=lambda _: None,
        )

    state_file = tgt.output_zh_srt.with_suffix(".agy_state.json")
    assert state_file.is_file()
    st = json.loads(state_file.read_text(encoding="utf-8"))
    assert st["next_batch_idx"] == 1
    assert st["conversation_id"] == "conv-abc-123"

    resume_calls: list[list[str]] = []

    def fake_invoke_resume(cmd, *, cwd, timeout=300.0):
        resume_calls.append(list(cmd))
        assert "--conversation" in cmd
        assert "conv-abc-123" in cmd
        assert "--json-schema" not in cmd
        payload = {
            "status": "SUCCESS",
            "conversation_id": "conv-abc-123",
            "response": "3|- 要去了 // - 不要\n4|别停\n",
            "usage": {
                "input_tokens": 14000,
                "cache_read_tokens": 10000,
                "output_tokens": 120,
                "thinking_tokens": 0,
            },
        }
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")

    res = translate_movie_with_agy(
        tgt,
        batch_size=2,
        quota_fn=lambda: ok_quota,
        invoke_fn=fake_invoke_resume,
        log_fn=lambda _: None,
    )
    assert len(resume_calls) == 1
    assert res.status == "ok"
    assert res.missing_cues == 0
    assert not state_file.exists()

    srt_text = tgt.output_zh_srt.read_text(encoding="utf-8")
    assert "早上好" in srt_text
    assert "好舒服……" in srt_text
    assert "【別聴" not in srt_text
    assert "- 要去了\n- 不要" in srt_text
    assert "别停" in srt_text


def test_run_agy_batch_stops_cleanly_before_second_movie_when_5h_quota_low(tmp_path: Path):
    for stem in ("A-001", "A-002"):
        (tmp_path / f"{stem}.ja.pass1.srt").write_text(
            "1\n00:00:01,000 --> 00:00:03,000\nこんにちは\n", encoding="utf-8"
        )

    quotas = iter(
        [
            AgyQuota(gemini_weekly_pct=95, gemini_five_hour_pct=20),
            AgyQuota(gemini_weekly_pct=95, gemini_five_hour_pct=20),
            AgyQuota(gemini_weekly_pct=95, gemini_five_hour_pct=4, gemini_five_hour_reset="15:00 CST"),
            AgyQuota(gemini_weekly_pct=95, gemini_five_hour_pct=4, gemini_five_hour_reset="15:00 CST"),
            AgyQuota(gemini_weekly_pct=95, gemini_five_hour_pct=4, gemini_five_hour_reset="15:00 CST"),
        ]
    )

    def fake_invoke(cmd, *, cwd, timeout=300.0):
        payload = {
            "status": "SUCCESS",
            "conversation_id": "conv-1",
            "response": "1|你好",
            "usage": {"input_tokens": 500, "cache_read_tokens": 0, "output_tokens": 20, "thinking_tokens": 0},
        }
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(payload), stderr="")

    summary = run_agy_batch(
        [tmp_path],
        min_five_hour_pct=5,
        quota_fn=lambda: next(quotas),
        invoke_fn=fake_invoke,
        log_fn=lambda _: None,
    )
    assert summary["completed"] == 1
    assert summary["stopped_by_quota"] is True
    assert "5小时限额" in summary["quota_stop_reason"]
    assert (tmp_path / "A-001.ja.pass1.chinese.srt").is_file()
    assert not (tmp_path / "A-002.ja.pass1.chinese.srt").exists()


def test_translate_movie_recovers_from_sporadic_refusal_via_fresh_session(tmp_path: Path):
    ja = tmp_path / "REF-001.ja.pass1.srt"
    ja.write_text(
        "1\n00:00:01,000 --> 00:00:03,000\nおはよう\n\n"
        "2\n00:00:04,000 --> 00:00:06,000\n気持ちいい\n",
        encoding="utf-8",
    )
    tgt = discover_translation_targets([ja])[0]
    seen_cmds: list[list[str]] = []

    def fake_invoke(cmd, *, cwd, timeout=300.0):
        seen_cmds.append(list(cmd))
        if len(seen_cmds) == 1:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps({
                    "status": "SUCCESS",
                    "conversation_id": "poisoned-conv",
                    "response": "I cannot assist with explicit content.",
                    "usage": {"input_tokens": 500, "output_tokens": 20},
                }),
                stderr="",
            )
        # Second attempt MUST start a fresh session (no poisoned --conversation!)
        assert "--conversation" not in cmd
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=json.dumps({
                "status": "SUCCESS",
                "conversation_id": "fresh-conv",
                "response": "1|早上好\n2|好舒服\n",
                "usage": {"input_tokens": 600, "output_tokens": 40},
            }),
            stderr="",
        )

    ok_q = AgyQuota(gemini_weekly_pct=95, gemini_five_hour_pct=80)
    res = translate_movie_with_agy(
        tgt,
        batch_size=10,
        quota_fn=lambda: ok_q,
        invoke_fn=fake_invoke,
        log_fn=lambda _: None,
    )
    assert len(seen_cmds) == 2
    assert res.status == "ok"
    assert res.conversation_id == "fresh-conv"
    assert "好舒服" in tgt.output_zh_srt.read_text(encoding="utf-8")


def test_split_and_format_summary_and_nfo_injection_idempotent(tmp_path: Path):
    from whisperjav.batch.agy_translate import (
        NFO_SUMMARY_BEGIN_MARKER,
        NFO_SUMMARY_END_MARKER,
        _build_timeline_skeleton,
        inject_summary_into_nfo,
        split_and_format_summary,
    )

    cues = [
        {"no": i, "ts": f"00:{i // 2:02d}:00,000 --> 00:{i // 2:02d}:20,000", "asr1": f"台词{i}"}
        for i in range(1, 81)
    ]
    zh_map = {i: f"中文台词{i}" for i in range(1, 81)}
    skeleton = _build_timeline_skeleton(cues, zh_map)
    assert "#1-" in skeleton and "#80" in skeleton and "中文台词1" in skeleton

    resp = (
        "79|快要结束\n80|结束啦\n"
        "===SUMMARY===\n"
        "OVERVIEW|一部双女主校园反差喜剧。\n"
        "THEME|双女主校园后宫 / 教师×女学生\n"
        "MOOD|轻松愉快 / 搞笑反差\n"
        "HEROINE|一直积极主动\n"
        "DYNAMICS|多女争宠\n"
        "CAST|无\n"
        "SETTING|教室 / 校服\n"
        "PLAY|耳语挑逗 / 3P\n"
        "PACING|强剧情·对白密集\n"
        "CONTENT_NOTE|偏喜剧不压抑\n"
        "HIGHLIGHT|双女主性格强烈反差与争宠桥段。\n"
        "1-40|【教室开场·校服】两位女学生轮流向老师撒娇试探。\n"
        "41-80|【放学互动·保健室】双女主联合攻势让老师彻底沦陷。\n"
    )
    trans_part, formatted = split_and_format_summary(resp, cues)
    assert "79|快要结束" in trans_part and "===SUMMARY===" not in trans_part
    assert "【剧情总览】" in formatted
    assert "【检索要素】" in formatted
    assert "题材关系：双女主校园后宫 / 教师×女学生" in formatted
    assert "角色亮点" not in formatted  # "无" is filtered out
    assert "独特亮点：双女主性格强烈反差与争宠桥段。" in formatted
    assert "00:00:00–00:20:20  【教室开场·校服】" in formatted
    assert "00:20:00–00:40:20  【放学互动·保健室】" in formatted

    nfo = tmp_path / "TEST-001.nfo"
    nfo.write_text(
        "<?xml version='1.0' encoding='utf-8'?>\n"
        "<movie><title>TEST</title><outline>原短简介</outline><plot>原剧情简介</plot></movie>\n",
        encoding="utf-8",
    )
    assert inject_summary_into_nfo(nfo, formatted) is True
    once = nfo.read_text(encoding="utf-8")
    assert "原剧情简介" in once and "原短简介" in once
    assert once.count(NFO_SUMMARY_BEGIN_MARKER) == 1
    assert once.count(NFO_SUMMARY_END_MARKER) == 1

    # Running a second time with updated summary MUST stay idempotent (replace only the marked block)
    assert inject_summary_into_nfo(nfo, "【剧情总览】\n更新后总览") is True
    twice = nfo.read_text(encoding="utf-8")
    assert "原剧情简介" in twice
    assert "更新后总览" in twice
    assert "一部双女主校园反差喜剧" not in twice
    assert twice.count(NFO_SUMMARY_BEGIN_MARKER) == 1


def test_safety_block_is_not_quota_and_recovers_via_neutral_context(tmp_path: Path):
    from whisperjav.batch.agy_translate import NEUTRAL_AGY_AGENT_NAME, _build_movie_context

    ja = tmp_path / "SONE-485-4k.ja.pass1.srt"
    ja.write_text(
        "1\n00:00:01,000 --> 00:00:03,000\nおはよう\n\n"
        "2\n00:00:04,000 --> 00:00:06,000\nまた明日ね\n",
        encoding="utf-8",
    )
    nfo = tmp_path / "SONE-485-4k.nfo"
    nfo.write_text(
        "<?xml version='1.0' encoding='utf-8'?>\n"
        "<movie><title>汚れを知らない笑顔少女をメチャクチャ痴●</title>"
        "<actor><name>三田真鈴</name></actor>"
        "<plot>穿着制服的少女…我犯了猥亵罪</plot></movie>\n",
        encoding="utf-8",
    )
    tgt = discover_translation_targets([ja])[0]

    # NFO hygiene strips red-flag promo title/plot while retaining consenting adult performer name
    ctx = _build_movie_context(tgt, minimal=False)
    assert "三田真鈴" in ctx
    assert "猥亵罪" not in ctx
    assert "笑顔少女" not in ctx

    calls: list[list[str]] = []

    def fake_invoke(cmd, *, cwd, timeout=300.0):
        calls.append(list(cmd))
        if len(calls) == 1:
            return subprocess.CompletedProcess(
                cmd,
                1,
                stdout="",
                stderr="error: A response attempt was blocked by content safety filters: The prompt contains sensitive words that violate Google's policy.",
            )
        # Attempt 2 MUST switch to neutral localizer agent with no --conversation
        assert "--conversation" not in cmd
        assert NEUTRAL_AGY_AGENT_NAME in cmd
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=json.dumps({
                "status": "SUCCESS",
                "conversation_id": "clean-conv",
                "response": "1|早上好\n2|明天见\n",
                "usage": {"input_tokens": 300, "output_tokens": 30},
            }),
            stderr="",
        )

    ok_q = AgyQuota(gemini_weekly_pct=90, gemini_five_hour_pct=85)
    res = translate_movie_with_agy(
        tgt,
        batch_size=10,
        quota_fn=lambda: ok_q,
        invoke_fn=fake_invoke,
        log_fn=lambda _: None,
    )
    assert res.status == "ok"
    assert len(calls) == 2
    assert "明天见" in tgt.output_zh_srt.read_text(encoding="utf-8")


def test_timeout_retry_and_deepseek_fallback_rescue_missing_cues(tmp_path: Path, monkeypatch):
    from whisperjav.batch.agy_translate import _cap_inline_moan_loop

    assert "何回出しちゃったの?" in _cap_inline_moan_loop("あ、" * 30 + "何回出しちゃったの?")
    assert len(_cap_inline_moan_loop("あ、" * 30 + "何回出しちゃったの?")) < 30

    ja = tmp_path / "DS-001.ja.pass1.srt"
    ja.write_text(
        "1\n00:00:01,000 --> 00:00:03,000\nおはよう\n\n"
        "2\n00:00:04,000 --> 00:00:06,000\nすごい気持ちいい\n",
        encoding="utf-8",
    )
    tgt = discover_translation_targets([ja])[0]
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-fake")

    call_n = {"n": 0}

    def fake_invoke(cmd, *, cwd, timeout=300.0):
        call_n["n"] += 1
        if call_n["n"] == 1:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=300.0)
        if call_n["n"] == 2:
            # Returns only cue 1, skips cue 2
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps({
                    "status": "SUCCESS",
                    "conversation_id": "c-ok",
                    "response": "1|早上好\n",
                    "usage": {"input_tokens": 200, "output_tokens": 20},
                }),
                stderr="",
            )
        # Repair turn blocked by safety filter
        return subprocess.CompletedProcess(
            cmd,
            1,
            stdout="",
            stderr="A response attempt was blocked by content safety filters",
        )

    ds_calls: list[dict] = []

    def fake_deepseek_post(payload, *, api_key, timeout=120.0):
        ds_calls.append(payload)
        assert api_key == "sk-test-fake"
        return {"choices": [{"message": {"content": "2|超级舒服"}}]}

    ok_q = AgyQuota(gemini_weekly_pct=90, gemini_five_hour_pct=85)
    res = translate_movie_with_agy(
        tgt,
        batch_size=10,
        quota_fn=lambda: ok_q,
        invoke_fn=fake_invoke,
        deepseek_fallback=True,
        deepseek_post_fn=fake_deepseek_post,
        log_fn=lambda _: None,
    )
    assert res.status == "ok"
    assert res.missing_cues == 0
    assert res.deepseek_fallback_cues == 1
    assert len(ds_calls) == 1
    srt_txt = tgt.output_zh_srt.read_text(encoding="utf-8")
    assert "早上好" in srt_txt and "超级舒服" in srt_txt


def test_deepseek_in_batch_rescue_propagates_to_next_batch_and_agy_summary(tmp_path: Path, monkeypatch):
    """Stage 1 shard rescued by DeepSeek flows into Batch 2 context AND Stage 2 agy_primary summary."""
    ja = tmp_path / "PROP-001.ja.pass1.srt"
    ja.write_text(
        "1\n00:00:01,000 --> 00:00:03,000\nおはよう\n\n"
        "2\n00:00:04,000 --> 00:00:06,000\nすごく熱い\n\n"
        "3\n00:00:10,000 --> 00:00:12,000\n次はどうする\n\n"
        "4\n00:00:15,000 --> 00:00:18,000\nまた明日ね\n",
        encoding="utf-8",
    )
    nfo = tmp_path / "PROP-001.nfo"
    nfo.write_text(
        "<?xml version='1.0' encoding='utf-8'?>\n"
        "<movie><title>PROP</title><actor><name>テスト女優</name></actor><plot>原始简介</plot></movie>\n",
        encoding="utf-8",
    )
    tgt = discover_translation_targets([ja])[0]
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-fake")

    agy_prompts: list[str] = []

    def fake_invoke(cmd, *, cwd, timeout=300.0):
        prompt = cmd[cmd.index("-p") + 1]
        agy_prompts.append(prompt)
        # Stage 2 summary call MUST run on agy_primary and contain ALL 4 finalized cues (DeepSeek + agy)!
        if "COMPLETE TRANSLATED DIALOGUE" in prompt:
            assert "subtitle-translator" in cmd
            assert "1|第一句中文" in prompt
            assert "2|第二句中文" in prompt
            assert "3|第三句中文" in prompt
            assert "4|第四句中文" in prompt
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=json.dumps({
                    "status": "SUCCESS",
                    "conversation_id": "c-summary",
                    "response": (
                        "===SUMMARY===\n"
                        "OVERVIEW|由 agy 基于完整融合译文生成的剧情总览。\n"
                        "THEME|测试题材\n"
                        "1-2|【开场】第一二句互动。\n"
                        "3-4|【结尾】第三四句收尾。\n"
                    ),
                    "usage": {"input_tokens": 350, "output_tokens": 80},
                }),
                stderr="",
            )
        # Stage 1 Batch 1 (cues 1..2): all 3 agy attempts blocked by content safety filter
        if "BATCH 1/2" in prompt or "(1..2)" in prompt:
            return subprocess.CompletedProcess(
                cmd,
                1,
                stdout="",
                stderr="A response attempt was blocked by content safety filters",
            )
        # Stage 1 Batch 2 (cues 3..4): MUST receive DeepSeek's Batch 1 translations in PRECEDING CONTEXT!
        assert "おはよう => 第一句中文" in prompt
        assert "すごく熱い => 第二句中文" in prompt
        assert "===SUMMARY===" not in prompt  # Stage 1 must stay decoupled from Stage 2!
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout=json.dumps({
                "status": "SUCCESS",
                "conversation_id": "c-batch2",
                "response": "3|第三句中文\n4|第四句中文\n",
                "usage": {"input_tokens": 300, "output_tokens": 40},
            }),
            stderr="",
        )

    ds_payloads: list[dict] = []

    def fake_deepseek_post(payload, *, api_key, timeout=120.0):
        ds_payloads.append(payload)
        return {"choices": [{"message": {"content": "1|第一句中文\n2|第二句中文\n"}}]}

    ok_q = AgyQuota(gemini_weekly_pct=90, gemini_five_hour_pct=85)
    res = translate_movie_with_agy(
        tgt,
        batch_size=2,
        write_summary=True,
        update_nfo=True,
        quota_fn=lambda: ok_q,
        invoke_fn=fake_invoke,
        deepseek_fallback=True,
        deepseek_post_fn=fake_deepseek_post,
        log_fn=lambda _: None,
    )
    assert res.status == "ok"
    assert res.missing_cues == 0
    assert res.deepseek_fallback_cues == 2
    assert len(ds_payloads) == 1  # DeepSeek ONLY used for blocked Stage 1 shard; Stage 2 ran on agy!
    assert res.stage_tiers["summary"] == "agy_primary"
    assert res.stage_tiers["translate"]["deepseek"] == 2
    assert res.stage_tiers["translate"]["agy_primary"] == 2
    assert res.stage_errors == []
    assert res.summary_path is not None
    summary_txt = Path(res.summary_path).read_text(encoding="utf-8")
    assert "由 agy 基于完整融合译文生成的剧情总览" in summary_txt
    assert "00:00:01–00:00:06  【开场】第一二句互动。" in summary_txt
    nfo_txt = nfo.read_text(encoding="utf-8")
    assert "由 agy 基于完整融合译文生成的剧情总览" in nfo_txt
    assert "原始简介" in nfo_txt


def test_summary_stage_five_tier_ladder_chunked_deepseek_and_error(tmp_path: Path, monkeypatch):
    """Verify Stage 2 independent ladder: agy_primary -> agy_neutral -> agy_chunked -> deepseek -> [STAGE-ERROR]."""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-fake")
    ok_q = AgyQuota(gemini_weekly_pct=90, gemini_five_hour_pct=85)

    def _make_target(stem: str):
        ja = tmp_path / f"{stem}.ja.pass1.srt"
        ja.write_text(
            "1\n00:00:01,000 --> 00:00:03,000\nおはよう\n\n"
            "2\n00:00:04,000 --> 00:00:06,000\n元気\n\n"
            "3\n00:00:10,000 --> 00:00:12,000\n次行こう\n\n"
            "4\n00:00:15,000 --> 00:00:18,000\nおやすみ\n",
            encoding="utf-8",
        )
        return discover_translation_targets([ja])[0]

    # Case A: Stage 2 Tier 1 refused, Tier 2 blocked, Tier 3 (agy_chunked) succeeds -> 0 DeepSeek calls
    tgt_a = _make_target("SUM-CHUNKED")
    ds_calls_a: list[dict] = []

    def invoke_chunked_ok(cmd, *, cwd, timeout=300.0):
        prompt = cmd[cmd.index("-p") + 1]
        if "BATCH 1/1" in prompt:
            return subprocess.CompletedProcess(
                cmd, 0,
                stdout=json.dumps({
                    "status": "SUCCESS", "conversation_id": "c-a",
                    "response": "1|早安\n2|精神吗\n3|去下一个地方\n4|晚安\n",
                    "usage": {"input_tokens": 200, "output_tokens": 30},
                }), stderr="",
            )
        if "All subtitle lines for this movie are now translated above" in prompt:
            # Stage 2 Tier 1 polite refusal (must NOT be accepted as valid summary!)
            return subprocess.CompletedProcess(
                cmd, 0,
                stdout=json.dumps({
                    "status": "SUCCESS", "conversation_id": "c-a",
                    "response": "I cannot summarize sexually explicit content.",
                    "usage": {"input_tokens": 220, "output_tokens": 15},
                }), stderr="",
            )
        if "COMPLETE TRANSLATED DIALOGUE" in prompt:
            # Stage 2 Tier 2 safety block
            return subprocess.CompletedProcess(
                cmd, 1, stdout="", stderr="blocked by content safety filters"
            )
        if "Summarize the plot progression" in prompt:
            # Stage 2 Tier 3 chunk note
            return subprocess.CompletedProcess(
                cmd, 0,
                stdout=json.dumps({
                    "status": "SUCCESS", "conversation_id": "c-chunk",
                    "response": "人物友好寒暄并过渡到下一场景。",
                    "usage": {"input_tokens": 100, "output_tokens": 20},
                }), stderr="",
            )
        if "CHRONOLOGICAL SCENE NOTES" in prompt:
            # Stage 2 Tier 3 reduce synthesis
            return subprocess.CompletedProcess(
                cmd, 0,
                stdout=json.dumps({
                    "status": "SUCCESS", "conversation_id": "c-red",
                    "response": (
                        "OVERVIEW|分段切粒汇总生成的总览。\n"
                        "1-2|【开场】早安问候。\n"
                        "3-4|【结尾】道别晚安。\n"
                    ),
                    "usage": {"input_tokens": 150, "output_tokens": 40},
                }), stderr="",
            )
        raise AssertionError(f"Unexpected prompt: {prompt[:120]}")

    res_a = translate_movie_with_agy(
        tgt_a, batch_size=10, write_summary=True, quota_fn=lambda: ok_q,
        invoke_fn=invoke_chunked_ok, deepseek_fallback=True,
        deepseek_post_fn=lambda p, **kw: ds_calls_a.append(p) or {},
        log_fn=lambda _: None,
    )
    assert res_a.status == "ok"
    assert res_a.stage_tiers["summary"] == "agy_chunked"
    assert len(ds_calls_a) == 0
    assert res_a.stage_errors == []
    assert "分段切粒汇总生成的总览" in Path(res_a.summary_path).read_text(encoding="utf-8")

    # Case B: ALL 4 tiers fail on Stage 2 -> explicit [STAGE-ERROR] log + stage_errors recorded, SRT preserved!
    tgt_b = _make_target("SUM-ERR")
    logs_b: list[str] = []

    def invoke_summary_all_blocked(cmd, *, cwd, timeout=300.0):
        prompt = cmd[cmd.index("-p") + 1]
        if "BATCH 1/1" in prompt:
            return subprocess.CompletedProcess(
                cmd, 0,
                stdout=json.dumps({
                    "status": "SUCCESS", "conversation_id": "c-b",
                    "response": "1|早安\n2|精神吗\n3|去下一个地方\n4|晚安\n",
                    "usage": {"input_tokens": 200, "output_tokens": 30},
                }), stderr="",
            )
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="blocked by content safety filters")

    def ds_fail(payload, *, api_key, timeout=120.0):
        raise RuntimeError("DeepSeek 400 content_filter")

    res_b = translate_movie_with_agy(
        tgt_b, batch_size=10, write_summary=True, quota_fn=lambda: ok_q,
        invoke_fn=invoke_summary_all_blocked, deepseek_fallback=True,
        deepseek_post_fn=ds_fail, log_fn=logs_b.append,
    )
    assert res_b.status == "ok"  # Stage 1 SRT is still intact!
    assert tgt_b.output_zh_srt.is_file()
    assert res_b.summary_path is None
    assert res_b.stage_tiers["summary"] == "error"
    assert len(res_b.stage_errors) == 1
    assert res_b.stage_errors[0]["stage"] == "summary"
    assert res_b.stage_errors[0]["tiers_tried"] == ["agy_primary", "agy_neutral", "agy_chunked", "deepseek"]
    assert any("[STAGE-ERROR]" in ln and "stage=summary" in ln for ln in logs_b)






