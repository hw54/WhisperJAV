from __future__ import annotations

import json
import urllib.error
from pathlib import Path

import pytest

from whisperjav.batch.gemini_translate import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_GEMINI_API_BASE,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_TRANSLATION_PROFILE,
    GEMINI_META_SUFFIX,
    GEMINI_SAFETY_NONE,
    GeminiQuotaExhaustedError,
    _build_movie_context,
    _build_timeline_skeleton,
    _cap_inline_moan_loop,
    discover_translation_targets,
    estimate_nominal_api_cost,
    estimate_usage_by_model_cost,
    inject_summary_into_nfo,
    normalize_gemini_models_base,
    parse_pipe_translations,
    resolve_gemini_api_config,
    resolve_translation_profile,
    run_gemini_batch,
    split_and_format_summary,
    translate_movie_with_gemini,
)
from whisperjav.batch.story_polish import clean_leaked_context_tags_in_srt


def _gemini_ok_resp(
    text: str,
    *,
    prompt_tokens: int = 1000,
    cached_tokens: int = 0,
    output_tokens: int = 100,
    thoughts_tokens: int = 0,
) -> dict:
    return {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": text}]},
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": prompt_tokens,
            "cachedContentTokenCount": cached_tokens,
            "candidatesTokenCount": output_tokens,
            "thoughtsTokenCount": thoughts_tokens,
        },
    }


def test_normalize_url_and_resolve_env_file(tmp_path: Path, monkeypatch):
    assert normalize_gemini_models_base("https://www.mnapi.com") == "https://www.mnapi.com/v1beta/models"
    assert normalize_gemini_models_base("https://www.mnapi.com/v1") == "https://www.mnapi.com/v1beta/models"
    assert normalize_gemini_models_base("https://www.mnapi.com/v1beta") == "https://www.mnapi.com/v1beta/models"
    assert normalize_gemini_models_base("https://www.mnapi.com/v1beta/models") == "https://www.mnapi.com/v1beta/models"

    monkeypatch.delenv("GEMINI_API_BASE", raising=False)
    monkeypatch.delenv("GEMINI_SITE_API_BASE", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_SITE_API_KEY", raising=False)

    envf = tmp_path / "gemini_site.env"
    envf.write_text(
        "GEMINI_SITE_API_BASE=https://www.mnapi.com\nGEMINI_SITE_API_KEY=sk-from-file\n",
        encoding="utf-8",
    )
    base, key = resolve_gemini_api_config(env_file=envf)
    assert base == "https://www.mnapi.com/v1beta/models"
    assert key == "sk-from-file"

    base2, key2 = resolve_gemini_api_config(api_base="https://alt.example/v1beta", api_key="sk-override", env_file=envf)
    assert base2 == "https://alt.example/v1beta/models"
    assert key2 == "sk-override"
    assert DEFAULT_GEMINI_API_BASE == "https://www.mnapi.com"
    assert DEFAULT_TRANSLATION_PROFILE == "grok"
    assert DEFAULT_GEMINI_MODEL == "gemini-3.5-flash-lite"

    p_grok = resolve_translation_profile("grok")
    assert p_grok["model"] == "grok-4.5-nsfw"
    assert p_grok["editor_model"] is None and p_grok["summary_model"] == "grok-4.5-nsfw"
    assert p_grok["enable_polish"] is False and p_grok["batch_size"] == 120

    p_grok_pol = resolve_translation_profile("grok", enable_polish=True)
    assert p_grok_pol["editor_model"] == "grok-4.5-nsfw" and p_grok_pol["enable_polish"] is True

    p_hyb = resolve_translation_profile("hybrid")
    assert p_hyb["model"] == "gemini-3.5-flash-lite"
    assert p_hyb["editor_model"] == "gemini-4-neon"
    assert p_hyb["summary_model"] == "gemini-4-neon"
    assert p_hyb["enable_polish"] is True and p_hyb["batch_size"] == 120

    p_neon = resolve_translation_profile("neon")
    assert p_neon["model"] == "gemini-4-neon"
    assert p_neon["editor_model"] is None and p_neon["enable_polish"] is False and p_neon["batch_size"] == 60

    p_fast = resolve_translation_profile("fast")
    assert p_fast["model"] == "gemini-3.5-flash-lite"
    assert p_fast["editor_model"] is None and p_fast["enable_polish"] is False and p_fast["batch_size"] == 120

    p_ovr = resolve_translation_profile("hybrid", enable_polish=False, batch_size=90)
    assert p_ovr["enable_polish"] is False and p_ovr["editor_model"] is None and p_ovr["batch_size"] == 90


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


def test_cjk_punctuation_stray_space_cleanup_and_simplified_tag(tmp_path: Path):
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
        "gemini-4-neon",
        uncached_input_tokens=10_000,
        cache_read_tokens=100_000,
        output_tokens=4_000,
        thinking_tokens=1_000,
    )
    # 10k * 3.00 + 100k * 0.15 + (4k + 1k) * 15.00 = 0.03 + 0.015 + 0.075 = $0.1200
    assert c["nominal_usd"] == pytest.approx(0.12, abs=1e-4)
    assert c["nominal_cny"] == pytest.approx(0.864, abs=1e-3)

    hyb = estimate_usage_by_model_cost(
        {
            "gemini-3.5-flash-lite": {"uncached_input_tokens": 20_000, "cache_read_tokens": 0, "output_tokens": 4_000, "thinking_tokens": 0},
            "gemini-4-neon": {"uncached_input_tokens": 10_000, "cache_read_tokens": 10_000, "output_tokens": 1_000, "thinking_tokens": 0},
        }
    )
    # flash-lite: 0.006 + 0.010 = 0.016; neon: 0.030 + 0.0015 + 0.015 = 0.0465 -> total 0.0625
    assert hyb["nominal_usd"] == pytest.approx(0.0625, abs=1e-4)
    assert DEFAULT_BATCH_SIZE >= 60


def test_discover_prefers_dual_asr_and_recognizes_legacy_and_gemini_meta(tmp_path: Path):
    d1 = tmp_path / "MOVIE-001"
    d1.mkdir()
    (d1 / "MOVIE-001.ja.pass1.srt").write_text("1\n00:00:01,000 --> 00:00:03,000\nこんにちは\n", encoding="utf-8")
    (d1 / "MOVIE-001.dual_asr.json").write_text('{"schema_version": 1, "items": []}', encoding="utf-8")

    # Legacy completed movie (.agy_meta.json) -> MUST skip even with upgrade_deepseek=True
    d2 = tmp_path / "MOVIE-002"
    d2.mkdir()
    (d2 / "MOVIE-002.dual_asr.json").write_text('{"schema_version": 1, "items": []}', encoding="utf-8")
    (d2 / "MOVIE-002.ja.pass1.chinese.srt").write_text("DONE\n", encoding="utf-8")
    (d2 / "MOVIE-002.ja.pass1.chinese.srt.agy_meta.json").write_text('{"status":"ok"}', encoding="utf-8")

    # Gemini completed movie (.gemini_meta.json) -> MUST skip even with upgrade_deepseek=True
    d3 = tmp_path / "MOVIE-003"
    d3.mkdir()
    (d3 / "MOVIE-003.dual_asr.json").write_text('{"schema_version": 1, "items": []}', encoding="utf-8")
    (d3 / "MOVIE-003.ja.pass1.chinese.srt").write_text("DONE\n", encoding="utf-8")
    (d3 / f"MOVIE-003.ja.pass1.chinese.srt{GEMINI_META_SUFFIX}").write_text('{"status":"ok"}', encoding="utf-8")

    targets = discover_translation_targets([tmp_path], upgrade_deepseek=True)
    assert [t.video_stem for t in targets] == ["MOVIE-001"]
    assert targets[0].source_kind == "dual_asr"


def test_translate_movie_native_v1beta_quota_checkpoint_and_resume(tmp_path: Path):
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
    tgt = discover_translation_targets([dual])[0]
    calls: list[tuple[str, dict]] = []

    def post_fail_batch2(url, payload, *, api_key, timeout=180.0):
        calls.append((url, payload))
        assert url == "https://www.mnapi.com/v1beta/models/gemini-4-neon:generateContent"
        assert api_key == "sk-test"
        assert payload["safetySettings"] == GEMINI_SAFETY_NONE
        assert payload["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}
        if len(calls) == 1:
            return _gemini_ok_resp("1|早上好\n2|好舒服…… 【別聴: 気持ちいいよ】\n", prompt_tokens=1200, output_tokens=60)
        return {"error": {"message": "用户额度不足, 剩余额度: $-0.095304", "code": "insufficient_user_quota"}}

    with pytest.raises(GeminiQuotaExhaustedError):
        translate_movie_with_gemini(
            tgt,
            profile="neon",
            api_base="https://www.mnapi.com",
            api_key="sk-test",
            batch_size=2,
            gemini_post_fn=post_fail_batch2,
            sleep_fn=lambda _: None,
            log_fn=lambda _: None,
        )

    state_file = tgt.output_zh_srt.with_suffix(".gemini_state.json")
    assert state_file.is_file()
    st = json.loads(state_file.read_text(encoding="utf-8"))
    assert st["next_batch_idx"] == 1
    assert len(st["history"]) == 2

    resume_calls: list[dict] = []

    def post_resume(url, payload, *, api_key, timeout=180.0):
        resume_calls.append(payload)
        # Multi-turn history from Batch 1 MUST be carried into Batch 2
        assert len(payload["contents"]) == 3
        return _gemini_ok_resp(
            "3|- 要去了 // - 不要\n4|别停\n",
            prompt_tokens=1400,
            cached_tokens=1000,
            output_tokens=80,
        )

    res = translate_movie_with_gemini(
        tgt,
        profile="neon",
        api_base="https://www.mnapi.com",
        api_key="sk-test",
        batch_size=2,
        gemini_post_fn=post_resume,
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )
    assert len(resume_calls) == 1
    assert res.status == "ok"
    assert res.missing_cues == 0
    assert res.cache_read_tokens == 1000
    assert not state_file.exists()
    assert tgt.output_zh_srt.with_name(f"{tgt.output_zh_srt.name}{GEMINI_META_SUFFIX}").is_file()

    srt_text = tgt.output_zh_srt.read_text(encoding="utf-8")
    assert "早上好" in srt_text
    assert "好舒服……" in srt_text
    assert "【別聴" not in srt_text
    assert "- 要去了\n- 不要" in srt_text
    assert "别停" in srt_text


def test_run_gemini_batch_stops_cleanly_on_quota_exhausted(tmp_path: Path):
    for stem in ("A-001", "A-002"):
        (tmp_path / f"{stem}.ja.pass1.srt").write_text(
            "1\n00:00:01,000 --> 00:00:03,000\nこんにちは\n", encoding="utf-8"
        )
    seen = {"n": 0}

    def fake_post(url, payload, *, api_key, timeout=180.0):
        seen["n"] += 1
        if seen["n"] == 1:
            return _gemini_ok_resp("1|你好\n")
        return {"error": {"message": "insufficient_user_quota", "code": "insufficient_user_quota"}}

    summary = run_gemini_batch(
        [tmp_path],
        profile="neon",
        api_base="https://www.mnapi.com",
        api_key="sk-test",
        gemini_post_fn=fake_post,
        log_fn=lambda _: None,
    )
    assert summary["completed"] == 1
    assert summary["stopped_by_quota"] is True
    assert "insufficient_user_quota" in summary["quota_stop_reason"]
    assert (tmp_path / "A-001.ja.pass1.chinese.srt").is_file()
    assert not (tmp_path / "A-002.ja.pass1.chinese.srt").exists()


def test_split_and_format_summary_and_nfo_injection_idempotent(tmp_path: Path):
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
        "CAST|无\n"
        "HIGHLIGHT|双女主性格强烈反差。\n"
        "1-40|【教室开场·校服】两位女学生轮流向老师撒娇试探。\n"
        "41-80|【放学互动·保健室】双女主联合攻势让老师彻底沦陷。\n"
    )
    trans_part, formatted = split_and_format_summary(resp, cues)
    assert "79|快要结束" in trans_part and "===SUMMARY===" not in trans_part
    assert "【剧情总览】" in formatted and "【检索要素】" in formatted and "角色亮点" not in formatted
    assert "00:00:00–00:20:20  【教室开场·校服】" in formatted

    nfo = tmp_path / "TEST-001.nfo"
    nfo.write_text(
        "<?xml version='1.0' encoding='utf-8'?>\n"
        "<movie><title>TEST</title><plot>原剧情简介</plot></movie>\n",
        encoding="utf-8",
    )
    assert inject_summary_into_nfo(nfo, formatted) is True
    assert inject_summary_into_nfo(nfo, "【剧情总览】\n更新后总览") is True
    twice = nfo.read_text(encoding="utf-8")
    assert "原剧情简介" in twice and "更新后总览" in twice and "一部双女主校园反差喜剧" not in twice


def test_safety_block_and_nfo_hygiene_and_moan_loop_cap(tmp_path: Path):
    assert "何回出しちゃったの?" in _cap_inline_moan_loop("あ、" * 30 + "何回出しちゃったの?")
    assert len(_cap_inline_moan_loop("あ、" * 30 + "何回出しちゃったの?")) < 30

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
    ctx = _build_movie_context(tgt, minimal=False)
    assert "三田真鈴" in ctx and "猥亵罪" not in ctx and "笑顔少女" not in ctx

    n = {"i": 0}

    def fake_post(url, payload, *, api_key, timeout=180.0):
        n["i"] += 1
        if n["i"] == 1:
            return {"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}}
        # Attempt 2 MUST switch to neutral system prompt & stateless single turn
        assert len(payload["contents"]) == 1
        assert "neutral Japanese-to-Simplified-Chinese" in payload["systemInstruction"]["parts"][0]["text"]
        return _gemini_ok_resp("1|早上好\n2|明天见\n")

    res = translate_movie_with_gemini(
        tgt,
        profile="neon",
        api_base="https://www.mnapi.com",
        api_key="sk-test",
        batch_size=10,
        gemini_post_fn=fake_post,
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )
    assert res.status == "ok" and n["i"] == 2
    assert res.stage_tiers["translate"]["gemini_neutral"] == 2
    assert "明天见" in tgt.output_zh_srt.read_text(encoding="utf-8")


def test_deepseek_in_batch_rescue_propagates_to_next_batch_and_gemini_summary(tmp_path: Path, monkeypatch):
    """Stage 1 shard rescued by DeepSeek flows into Batch 2 context AND Stage 2 gemini_primary summary."""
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
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds-fake")

    def fake_gemini_post(url, payload, *, api_key, timeout=180.0):
        prompt = payload["contents"][-1]["parts"][0]["text"]
        if "COMPLETE TRANSLATED DIALOGUE" in prompt:
            assert "1|第一句中文" in prompt and "2|第二句中文" in prompt
            assert "3|第三句中文" in prompt and "4|第四句中文" in prompt
            return _gemini_ok_resp(
                "===SUMMARY===\n"
                "OVERVIEW|由 Gemini 基于完整融合译文生成的剧情总览。\n"
                "THEME|测试题材\n"
                "1-2|【开场】第一二句互动。\n"
                "3-4|【结尾】第三四句收尾。\n"
            )
        if "BATCH 1/2" in prompt or "(1..2)" in prompt:
            return {"promptFeedback": {"blockReason": "SAFETY"}}
        # Batch 2 MUST receive DeepSeek's Batch 1 translations in PRECEDING CONTEXT
        assert "おはよう => 第一句中文" in prompt
        assert "すごく熱い => 第二句中文" in prompt
        assert "===SUMMARY===" not in prompt
        return _gemini_ok_resp("3|第三句中文\n4|第四句中文\n")

    ds_payloads: list[dict] = []

    def fake_ds_post(payload, *, api_key, timeout=120.0):
        ds_payloads.append(payload)
        return {"choices": [{"message": {"content": "1|第一句中文\n2|第二句中文\n"}}]}

    res = translate_movie_with_gemini(
        tgt,
        profile="neon",
        api_base="https://www.mnapi.com",
        api_key="sk-test",
        batch_size=2,
        write_summary=True,
        update_nfo=True,
        deepseek_fallback=True,
        gemini_post_fn=fake_gemini_post,
        deepseek_post_fn=fake_ds_post,
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )
    assert res.status == "ok" and res.missing_cues == 0
    assert res.deepseek_fallback_cues == 2
    assert len(ds_payloads) == 1  # Stage 2 handled by gemini_primary!
    assert res.stage_tiers["summary"] == "gemini_primary"
    assert res.stage_errors == []
    assert "由 Gemini 基于完整融合译文生成的剧情总览" in Path(res.summary_path).read_text(encoding="utf-8")
    assert "由 Gemini 基于完整融合译文生成的剧情总览" in nfo.read_text(encoding="utf-8")


def test_summary_stage_five_tier_ladder_chunked_and_stage_error(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds-fake")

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

    # Case A: Stage 2 Tier 1 refused -> Tier 2 blocked -> Tier 3 gemini_chunked OK (0 DeepSeek calls)
    tgt_a = _make_target("SUM-CHUNKED")
    ds_calls: list[dict] = []

    def post_chunked_ok(url, payload, *, api_key, timeout=180.0):
        prompt = payload["contents"][-1]["parts"][0]["text"]
        if "BATCH 1/1" in prompt:
            return _gemini_ok_resp("1|早安\n2|精神吗\n3|去下一个地方\n4|晚安\n")
        if "All subtitle lines for this movie are now translated above" in prompt:
            return _gemini_ok_resp("I cannot summarize sexually explicit content.")
        if "COMPLETE TRANSLATED DIALOGUE" in prompt:
            return {"promptFeedback": {"blockReason": "SAFETY"}}
        if "Summarize the plot progression" in prompt:
            return _gemini_ok_resp("人物友好寒暄并过渡到下一场景。")
        if "CHRONOLOGICAL SCENE NOTES" in prompt:
            return _gemini_ok_resp("OVERVIEW|分段切粒汇总生成的总览。\n1-2|【开场】早安。\n3-4|【结尾】晚安。\n")
        raise AssertionError(f"Unexpected prompt: {prompt[:120]}")

    res_a = translate_movie_with_gemini(
        tgt_a,
        profile="neon",
        api_base="https://www.mnapi.com",
        api_key="sk-test",
        batch_size=10,
        write_summary=True,
        gemini_post_fn=post_chunked_ok,
        deepseek_post_fn=lambda p, **kw: ds_calls.append(p) or {},
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )
    assert res_a.status == "ok" and res_a.stage_tiers["summary"] == "gemini_chunked"
    assert len(ds_calls) == 0 and res_a.stage_errors == []

    # Case B: ALL 4 tiers fail on Stage 2 -> explicit [STAGE-ERROR] log, SRT preserved
    tgt_b = _make_target("SUM-ERR")
    logs_b: list[str] = []

    def post_summary_blocked(url, payload, *, api_key, timeout=180.0):
        prompt = payload["contents"][-1]["parts"][0]["text"]
        if "BATCH 1/1" in prompt:
            return _gemini_ok_resp("1|早安\n2|精神吗\n3|去下一个地方\n4|晚安\n")
        return {"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}}

    res_b = translate_movie_with_gemini(
        tgt_b,
        profile="neon",
        api_base="https://www.mnapi.com",
        api_key="sk-test",
        batch_size=10,
        write_summary=True,
        gemini_post_fn=post_summary_blocked,
        deepseek_post_fn=lambda p, **kw: (_ for _ in ()).throw(RuntimeError("DeepSeek 400 content_filter")),
        sleep_fn=lambda _: None,
        log_fn=logs_b.append,
    )
    assert res_b.status == "ok" and tgt_b.output_zh_srt.is_file()
    assert res_b.stage_tiers["summary"] == "error"
    assert res_b.stage_errors[0]["tiers_tried"] == ["gemini_primary", "gemini_neutral", "gemini_chunked", "deepseek"]
    assert any("[STAGE-ERROR]" in ln and "stage=summary" in ln for ln in logs_b)


def test_hybrid_profile_runs_flash_lite_draft_neon_p4_and_cached_summary(tmp_path: Path):
    dual = tmp_path / "HYB-001.dual_asr.json"
    dual.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "items": [
                    {"no": 1, "ts": "00:00:01,000 --> 00:00:03,000", "asr1": "もうこんな30点取って…すみません", "asr2": "もう30点取ってすみません", "cer": 0.2, "dist": 2},
                    {"no": 2, "ts": "00:00:05,000 --> 00:00:07,000", "asr1": "先っぽから出てるよ", "asr2": "先っぽから出てるよ", "cer": 0.0, "dist": 0},
                    {"no": 3, "ts": "00:00:10,000 --> 00:00:12,000", "asr1": "また明日ね", "asr2": "また明日ね", "cer": 0.0, "dist": 0},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    tgt = discover_translation_targets([dual])[0]
    seen_urls: list[str] = []

    def fake_post(url, payload, *, api_key, timeout=180.0):
        seen_urls.append(url)
        prompt = payload["contents"][-1]["parts"][0]["text"]
        if url.endswith("/gemini-3.5-flash-lite:generateContent"):
            return _gemini_ok_resp("1|居然考30分……对不起。\n2|前端流出来了哦。\n3|明天见。\n", prompt_tokens=600, output_tokens=80)
        if url.endswith("/gemini-4-neon:generateContent"):
            if "SUBTITLE DRAFT" in prompt:
                # Stage 1.5 P4 Chief Editor surgical fixes
                return _gemini_ok_resp("1|- 居然考30分…… // - 对不起。\n2|龟头流出来了哦。\n", prompt_tokens=900, output_tokens=50)
            if "Assuming your surgical fixes above" in prompt:
                # Stage 2 MUST reuse Stage 1.5's warm p4_history (3 messages in contents!)
                assert len(payload["contents"]) == 3
                return _gemini_ok_resp(
                    "===SUMMARY===\nOVERVIEW|共享缓存摘要。\n1-3|【开场】师生互动。\n",
                    prompt_tokens=1050,
                    cached_tokens=800,
                    output_tokens=60,
                )
        raise AssertionError(f"Unexpected call: {url} | {prompt[:80]}")

    res = translate_movie_with_gemini(
        tgt,
        profile="hybrid",
        api_base="https://www.mnapi.com",
        api_key="sk-test",
        write_summary=True,
        gemini_post_fn=fake_post,
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )
    assert res.status == "ok"
    assert res.profile == "hybrid"
    assert res.model == "gemini-3.5-flash-lite"
    assert res.editor_model == "gemini-4-neon"
    assert res.summary_model == "gemini-4-neon"
    assert res.polish_edits == 2
    assert res.stage_tiers["polish"] == "gemini_primary"
    assert res.stage_tiers["summary"] == "gemini_primary"
    assert "gemini-3.5-flash-lite" in res.usage_by_model
    assert "gemini-4-neon" in res.usage_by_model
    assert res.usage_by_model["gemini-4-neon"]["cache_read_tokens"] == 800
    srt_txt = tgt.output_zh_srt.read_text(encoding="utf-8")
    assert "- 居然考30分……\n- 对不起。" in srt_txt
    assert "龟头流出来了哦。" in srt_txt
    assert "共享缓存摘要" in Path(res.summary_path).read_text(encoding="utf-8")


def test_grok_profile_with_polish_and_summary(tmp_path):
    """profile=grok with enable_polish=True runs Grok streaming Stage 1 + Stage 1.5 P4 + Stage 2 summary."""
    dual = tmp_path / "GROK-001.dual_asr.json"
    dual.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "items": [
                    {"no": 1, "ts": "00:00:01,000 --> 00:00:03,000", "asr1": "もうこんな30点…すみません", "asr2": ""},
                    {"no": 2, "ts": "00:00:04,000 --> 00:00:06,000", "asr1": "先っぽから出てるよ", "asr2": ""},
                    {"no": 3, "ts": "00:00:07,000 --> 00:00:09,000", "asr1": "また明日ね", "asr2": ""},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    tgt = discover_translation_targets([dual])[0]
    seen_models: list[str] = []

    def fake_grok_stream(url, payload, *, api_key, timeout=240.0):
        assert url.endswith("/v1/chat/completions")
        seen_models.append(payload["model"])
        user_txt = payload["messages"][-1]["content"]
        if "SUBTITLE DRAFT" in user_txt:
            assert " | H:" not in user_txt  # H:hiragana stripped in lean Stage 1.5
            return (
                "（顶圈）\n1|- 居然考30分…… // - 对不起。\n2|龟头流出来了哦。\n",
                {"prompt_tokens": 500, "completion_tokens": 40},
            )
        if "===SUMMARY===" in user_txt:
            return (
                "（顶圈）\n===SUMMARY===\nOVERVIEW|Grok摘要测试。\n1-3|【开场】师生互动。\n",
                {"prompt_tokens": 600, "completion_tokens": 50},
            )
        return (
            "（顶圈）「翻译」\n1|居然考30分……对不起。\n2|前端流出来了哦。\n3|明天见。\n",
            {"prompt_tokens": 400, "completion_tokens": 45},
        )

    res = translate_movie_with_gemini(
        tgt,
        profile="grok",
        enable_polish=True,
        api_base="https://www.mnapi.com",
        api_key="sk-grok-test",
        write_summary=True,
        grok_stream_fn=fake_grok_stream,
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )
    assert res.status == "ok"
    assert res.profile == "grok"
    assert res.model == "grok-4.5-nsfw"
    assert res.editor_model == "grok-4.5-nsfw"
    assert res.polish_edits == 2
    assert seen_models == ["grok-4.5-nsfw", "grok-4.5-nsfw", "grok-4.5-nsfw"]
    srt_txt = tgt.output_zh_srt.read_text(encoding="utf-8")
    assert "- 居然考30分……\n- 对不起。" in srt_txt
    assert "龟头流出来了哦。" in srt_txt
    assert "Grok摘要测试" in Path(res.summary_path).read_text(encoding="utf-8")


def test_grok_http500_compliance_bisects_then_deepseek_rescues(tmp_path, monkeypatch):
    """Repeated HTTP 500 compliance block on Grok bisects into 15-cue chunks and uses DeepSeek ONLY for blocked chunk."""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds-test")
    dual = tmp_path / "GROK-500.dual_asr.json"
    cues = [
        {"no": i, "ts": f"00:00:{i:02d},000 --> 00:00:{i:02d},900", "asr1": f"セリフ{i}", "asr2": ""}
        for i in range(1, 31)
    ]
    dual.write_text(json.dumps({"schema_version": 1, "items": cues}, ensure_ascii=False), encoding="utf-8")
    tgt = discover_translation_targets([dual])[0]

    def fake_grok_stream(url, payload, *, api_key, timeout=240.0):
        user_txt = payload["messages"][-1]["content"]
        # Full 30-cue batch OR chunk containing line 20 triggers mnapi.com HTTP 500 compliance block
        if "20|セリフ20" in user_txt:
            raise urllib.error.HTTPError(url, 500, "Internal Server Error", hdrs=None, fp=None)
        # First 15-cue sub-batch (1..15) passes cleanly on Grok!
        lines = [f"{i}|Grok译文{i}" for i in range(1, 16)]
        return "\n".join(lines), {"prompt_tokens": 300, "completion_tokens": 80}

    def fake_ds_post(payload, *, api_key, timeout=120.0):
        lines = [f"{i}|DS兜底{i}" for i in range(16, 31)]
        return {"choices": [{"message": {"content": "\n".join(lines)}}]}

    res = translate_movie_with_gemini(
        tgt,
        profile="grok",
        api_base="https://www.mnapi.com",
        api_key="sk-grok-test",
        batch_size=30,
        grok_stream_fn=fake_grok_stream,
        deepseek_post_fn=fake_ds_post,
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )
    assert res.status == "ok"
    assert res.missing_cues == 0
    assert res.stage_tiers["translate"]["gemini_chunked"] == 15
    assert res.stage_tiers["translate"]["deepseek"] == 15
    srt_txt = tgt.output_zh_srt.read_text(encoding="utf-8")
    assert "Grok译文1" in srt_txt and "DS兜底20" in srt_txt


def test_grok_transient_outage_saves_checkpoint_without_deepseek(tmp_path, monkeypatch):
    """Non-compliance transient outage (e.g. timeout/502) does NOT jump to DeepSeek; saves per-movie checkpoint."""
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds-test")
    dual = tmp_path / "GROK-NET.dual_asr.json"
    cues = [
        {"no": i, "ts": f"00:00:{i:02d},000 --> 00:00:{i:02d},900", "asr1": f"台詞{i}", "asr2": ""}
        for i in range(1, 7)
    ]
    dual.write_text(json.dumps({"schema_version": 1, "items": cues}, ensure_ascii=False), encoding="utf-8")
    tgt = discover_translation_targets([dual])[0]
    ds_called = False

    def fake_grok_stream(url, payload, *, api_key, timeout=240.0):
        raise TimeoutError("relay read timed out")

    def fake_ds_post(payload, *, api_key, timeout=120.0):
        nonlocal ds_called
        ds_called = True
        return {"choices": [{"message": {"content": "1|x"}}]}

    with pytest.raises(RuntimeError, match="transient error"):
        translate_movie_with_gemini(
            tgt,
            profile="grok",
            api_base="https://www.mnapi.com",
            api_key="sk-grok-test",
            grok_stream_fn=fake_grok_stream,
            deepseek_post_fn=fake_ds_post,
            sleep_fn=lambda _: None,
            log_fn=lambda _: None,
        )
    assert ds_called is False
    assert tgt.output_zh_srt.with_suffix(".gemini_state.json").is_file()


def test_cap_inline_kana_repetition_loops():
    from whisperjav.batch.gemini_translate import _cap_inline_moan_loop

    raw_gari = "お腹はほら、あっ…ぐりぐり" + "がり" * 30
    out_gari = _cap_inline_moan_loop(raw_gari)
    assert len(out_gari) < 30 and ("がり" * 5) not in out_gari

    raw_ta = "た" * 60
    assert _cap_inline_moan_loop(raw_ta) == "たたた…"

    normal = "もうこんな30点とか取って…すみません。"
    assert _cap_inline_moan_loop(normal) == normal


def test_p0_homophone_prior_and_p1_strict_pure_moan_filter(tmp_path):
    from whisperjav.batch.gemini_translate import (
        _load_lean_grok_rules,
        _load_rich_jav_rules,
        _load_target_cues,
        is_strict_pure_moan_ja,
    )

    # P0: homophone prior present in both Grok & Gemini rules
    for rules in (_load_lean_grok_rules(), _load_rich_jav_rules()):
        assert "イッた" in rules and "童貞" in rules and "アラブッ" in rules

    # P1: strict pure-moan filter drops pure moans, NEVER drops real words like はい/いいよ/やだ
    assert is_strict_pure_moan_ja("ああっ…んっ…") is True
    assert is_strict_pure_moan_ja("はい") is False
    assert is_strict_pure_moan_ja("いいよ") is False
    assert is_strict_pure_moan_ja("やだ") is False

    dual = tmp_path / "MOAN-001.dual_asr.json"
    dual.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "items": [
                    {"no": 1, "ts": "00:00:01,000 --> 00:00:03,000", "asr1": "ああっ…んっ", "asr2": "んっ"},
                    {"no": 2, "ts": "00:00:04,000 --> 00:00:06,000", "asr1": "はい、わかりました", "asr2": ""},
                    {"no": 3, "ts": "00:00:07,000 --> 00:00:09,000", "asr1": "ああっ", "asr2": "やめて"},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    tgt = discover_translation_targets([dual])[0]
    cues_filtered, _ = _load_target_cues(tgt, drop_pure_moans=True)
    # Cue 1 dropped, Cue 2 kept, Cue 3 kept because asr2 has real speech ("やめて")!
    assert len(cues_filtered) == 2
    assert [c["no"] for c in cues_filtered] == [1, 2]
    assert cues_filtered[0]["asr1"] == "はい、わかりました"
    assert cues_filtered[1]["asr2"] == "やめて"


def test_p2_split_long_cues_on_pauses():
    from whisperjav.batch.dual_asr import split_long_cues_on_pauses

    entries = [
        (1, "00:59:01,000 --> 00:59:09,000", "こんばんは…夜の検温のお時間ですよ。"),
        (2, "00:59:10,000 --> 00:59:12,000", "大丈夫ですか?"),
    ]
    out = split_long_cues_on_pauses(entries, max_dur_sec=4.0)
    assert len(out) == 3
    assert out[0][2] == "こんばんは…"
    assert out[1][2] == "夜の検温のお時間ですよ。"
    assert out[2][2] == "大丈夫ですか?"


def test_low_trust_external_sub_gate_and_conditional_injection(tmp_path):
    from whisperjav.batch.gemini_translate import (
        attach_low_trust_ext_hints,
        evaluate_external_sub_gate,
        find_external_chinese_subtitle,
    )

    # 1. Build 12 dual_asr cues: 2 diff cues (no=1, no=5), 10 clean non-diff cues
    items = []
    for i in range(1, 13):
        t0 = i * 5
        t1 = t0 + 3
        a1 = "キミのお手だよね" if i == 1 else ("アラブッ!" if i == 5 else f"普通のセリフ{i}")
        a2 = "君どうってだよね" if i == 1 else ("あらべ" if i == 5 else a1)
        items.append(
            {
                "no": i,
                "ts": f"00:00:{t0:02d},000 --> 00:00:{t1:02d},000",
                "asr1": a1,
                "asr2": a2,
                "cer": 0.5 if i in (1, 5) else 0.0,
                "dist": 4 if i in (1, 5) else 0,
            }
        )
    dual = tmp_path / "EXT-001.dual_asr.json"
    dual.write_text(json.dumps({"schema_version": 1, "items": items}, ensure_ascii=False), encoding="utf-8")

    # Valid Chinese external sub shifted by +2.0s (so best_dt = -2.0s) + 1 ad line
    ext_lines = ["1\n00:00:00,000 --> 00:00:02,000\n本片由 X1080X.TV 压制制作 https://www.hdd600.com\n"]
    for i in range(1, 13):
        t0 = i * 5 + 2
        t1 = t0 + 3
        txt = "你是处男吧" if i == 1 else ("真的不可以" if i == 5 else f"普通台词{i}")
        ext_lines.append(f"{i + 1}\n00:00:{t0:02d},000 --> 00:00:{t1:02d},000\n{txt}\n")
    ext_chs = tmp_path / "EXT-001-C.chs.srt"
    ext_chs.write_text("\n".join(ext_lines), encoding="utf-8")

    # Negative controls: Korean sub & split-CD sub
    ext_ko = tmp_path / "EXT-001-KO.srt"
    ext_ko.write_text("\n".join(f"{i}\n00:00:{i*5:02d},000 --> 00:00:{i*5+2:02d},000\n안녕하세요 테스트입니다\n" for i in range(1, 13)), encoding="utf-8")
    ext_cd = tmp_path / "EXT-001-A.DMM.srt"
    ext_cd.write_text("\n".join(ext_lines), encoding="utf-8")

    assert find_external_chinese_subtitle(tmp_path, "EXT-001") == ext_chs
    assert evaluate_external_sub_gate(items, ext_ko)["pass"] is False
    assert evaluate_external_sub_gate(items, ext_cd)["pass"] is False

    # End-to-end translate_movie_with_gemini check: only diff cues (#1, #5) get 【外挂参考: ...】,
    # system prompt gets LOW-TRUST rule, and leaked 【外挂参考:...】 is stripped on writeback!
    tgt = discover_translation_targets([dual])[0]
    assert tgt.ext_sub_path == ext_chs
    captured_sys: list[str] = []
    captured_user: list[str] = []

    def fake_grok(url, payload, *, api_key, timeout=240.0):
        captured_sys.append(payload["messages"][0]["content"])
        captured_user.append(payload["messages"][-1]["content"])
        # Intentionally echo a leaked 【外挂参考:...】 tag on line 1 to verify sanitizer strips it
        out = [f"{i}|普通台词{i}" for i in range(1, 13)]
        out[0] = "1|你是处男吧 【外挂参考: 你是处男吧】"
        out[4] = "5|真的不可以"
        return "\n".join(out), {"prompt_tokens": 300, "completion_tokens": 100}

    res = translate_movie_with_gemini(
        tgt,
        profile="grok",
        api_base="https://api.mnapi.com",
        api_key="sk-test",
        ext_sub_ref=True,
        grok_stream_fn=fake_grok,
        sleep_fn=lambda _: None,
        log_fn=lambda _: None,
    )
    assert res.status == "ok"
    assert "LOW-TRUST EXTERNAL SUBTITLE HINT" in captured_sys[0]
    assert "【外挂参考: 你是处男吧】" in captured_user[0]
    assert "【外挂参考: 真的不可以】" in captured_user[0]
    # Clean non-diff cue #2 MUST NOT receive external hint!
    assert "普通台词2" not in captured_user[0]
    # Leaked tag stripped from final SRT!
    final_srt = tgt.output_zh_srt.read_text(encoding="utf-8")
    assert "外挂参考" not in final_srt
    assert "你是处男吧" in final_srt


def test_grok_ssl_unexpected_eof_rides_through_extended_backoff():
    from whisperjav.batch.gemini_translate import call_grok_chat_completions

    attempts = {"n": 0}
    sleeps: list[float] = []

    def flaky_stream(url, payload, *, api_key, timeout=240.0):
        attempts["n"] += 1
        if attempts["n"] <= 4:
            raise urllib.error.URLError("[SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in violation of protocol")
        return "1|成功扛过闪断", {"prompt_tokens": 100, "completion_tokens": 10}

    txt, usage = call_grok_chat_completions(
        chat_url="https://api.mnapi.com/v1/chat/completions",
        api_key="sk-test",
        model="grok-4.5",
        system_text="sys",
        contents=[{"role": "user", "parts": [{"text": "1|テスト"}]}],
        retries=2,  # even with retries=2, SSL EOF gets extended 4-retry ride-through (~75s)
        stream_fn=flaky_stream,
        sleep_fn=sleeps.append,
    )
    assert txt == "1|成功扛过闪断"
    assert attempts["n"] == 5
    assert sleeps == [5.0, 10.0, 20.0, 40.0]


def test_summary_quality_gate_and_nfo_anchor_stripping(tmp_path):
    from whisperjav.batch.gemini_translate import (
        NFO_SUMMARY_BEGIN_MARKER,
        NFO_SUMMARY_END_MARKER,
        TranslationTarget,
        _build_movie_context,
        _is_valid_summary,
    )

    # 1. Valid diverse timeline passes
    good = (
        "【剧情总览】\n新婚甜宠日常。\n\n【分场时间轴】\n"
        "00:00:14–00:02:29  【回家迎接】妻子迎接丈夫回家并准备晚餐咖喱。\n"
        "00:13:33–00:34:05  【浴室共浴】两人在浴室互相清洗并亲密互动。\n"
        "01:17:11–01:29:14  【装修上门】丈夫外出后工务店员工上门看装修。\n"
    )
    assert _is_valid_summary(good) is True

    # 2. MILD-713 style template-repetition hallucination (same 8-char phrase >= 4 times) rejected
    rep_bad = (
        "【剧情总览】\n幻觉总览。\n\n【分场时间轴】\n"
        "00:00:14–00:02:29  【客厅】丈夫射精后妻子继续侍奉承包商。\n"
        "00:13:33–00:34:05  【浴室】丈夫射精后妻子继续侍奉承包商。\n"
        "00:36:27–00:41:16  【卧室】丈夫射精后妻子继续侍奉承包商。\n"
        "00:42:48–00:49:45  【卧室】丈夫射精后妻子继续侍奉承包商。\n"
    )
    assert _is_valid_summary(rep_bad) is False

    # 3. Raw pipe leak (`|`) in timeline rejected
    pipe_bad = (
        "【剧情总览】\n总览。\n\n【分场时间轴】\n"
        "00:01:00–00:05:00  【开场】卧室沙发裸体|异常格式。\n"
        "00:10:00–00:15:00  【中段】卧室沙发裸体|异常格式。\n"
        "00:20:00–00:25:00  【尾段】正常结束。\n"
    )
    assert _is_valid_summary(pipe_bad) is False

    # 4. Duplicate start timestamps >= 3 times rejected
    ts_bad = (
        "【剧情总览】\n总览。\n\n【分场时间轴】\n"
        "01:30:54–01:32:00  【场1】第一段内容。\n"
        "01:30:54–01:35:00  【场2】第二段内容。\n"
        "01:30:54–01:40:00  【场3】第三段内容。\n"
    )
    assert _is_valid_summary(ts_bad) is False

    # 5. _build_movie_context(include_nfo_plot=True) includes official plot & strips old injected summary
    nfo = tmp_path / "MILD-713.nfo"
    nfo.write_text(
        f"<?xml version='1.0' encoding='utf-8'?><movie>"
        f"<title>MILD-713 麻倉憂が奥さんになってあげる</title>"
        f"<plot>新婚生活体验！\n\n{NFO_SUMMARY_BEGIN_MARKER}\n旧承包商幻觉\n{NFO_SUMMARY_END_MARKER}</plot>"
        f"<actor><name>麻倉憂</name></actor></movie>",
        encoding="utf-8",
    )
    tgt = TranslationTarget(
        video_stem="MILD-713",
        source_kind="dual_asr",
        dual_asr_path=None,
        ja_srt_path=None,
        nfo_path=nfo,
        output_zh_srt=tmp_path / "MILD-713.ja.pass1.chinese.srt",
    )
    ctx_no_plot = _build_movie_context(tgt, include_nfo_plot=False)
    assert "新婚生活体验" not in ctx_no_plot
    ctx_with_plot = _build_movie_context(tgt, include_nfo_plot=True)
    assert "新婚生活体验" in ctx_with_plot
    assert "旧承包商幻觉" not in ctx_with_plot


def test_grok_http400_content_safety_policy_raises_safety_blocked():
    """HTTP 400 with Chinese '内容安全策略拒绝' or 'request_filtered' must trigger GeminiSafetyBlockedError."""
    import io
    import urllib.error
    from whisperjav.batch.gemini_translate import GeminiSafetyBlockedError, call_grok_chat_completions

    for body_text in (
        '{"error":{"message":"提示词被内容安全策略拒绝，请修改后再试。","type":"upstream_error"}}',
        '{"error":{"message":"Request rejected by policy (code: request_filtered)","code":"request_rejected"}}',
    ):
        def _fake_stream(url, payload, *, api_key, timeout, _body=body_text):
            raise urllib.error.HTTPError(
                url=url,
                code=400,
                msg="Bad Request",
                hdrs=None,
                fp=io.BytesIO(_body.encode("utf-8")),
            )

        with pytest.raises(GeminiSafetyBlockedError):
            call_grok_chat_completions(
                chat_url="https://api.mnapi.com/v1/chat/completions",
                api_key="test-key",
                model="grok-4.5",
                system_text="sys",
                contents=[{"role": "user", "parts": [{"text": "hello"}]}],
                stream_fn=_fake_stream,
                sleep_fn=lambda _: None,
            )
