from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

FEISHU_TOKEN_URL = "https://open.feishu.cn/open-apis/auth/v3/tenant_access_token/internal"
FEISHU_MESSAGE_URL = "https://open.feishu.cn/open-apis/im/v1/messages"
DEFAULT_FALLBACK_ENV_FILES = (
    Path.home() / ".config" / "slopemax" / "s3-daily.env",
    Path.home() / ".config" / "slopemax" / "s0.env",
)
MAX_ERRORS_IN_MESSAGE = 15
MAX_ERROR_TEXT_LEN = 220


def infer_receive_id_type(receive_id: str) -> str:
    rid = receive_id.strip()
    if rid.startswith("oc_"):
        return "chat_id"
    if rid.startswith("ou_"):
        return "open_id"
    if rid.startswith("on_"):
        return "union_id"
    if "@" in rid:
        return "email"
    return "user_id"


def _parse_dotenv_file(path: Path) -> dict[str, str]:
    parsed: dict[str, str] = {}
    if not path.is_file():
        return parsed
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key:
            parsed[key] = val
    return parsed


def load_feishu_credentials(
    env: Mapping[str, str] | None = None,
    *,
    env_file: Path | None = None,
) -> dict[str, str]:
    source = dict(env if env is not None else os.environ)
    needed = ("FEISHU_APP_ID", "FEISHU_APP_SECRET", "FEISHU_RECEIVE_ID", "FEISHU_RECEIVE_ID_TYPE")
    creds = {k: source.get(k, "").strip() for k in needed}

    candidate_files: list[Path] = []
    if env_file is not None:
        candidate_files.append(env_file)
    elif source.get("FEISHU_ENV_FILE"):
        candidate_files.append(Path(source["FEISHU_ENV_FILE"]).expanduser())
    candidate_files.extend(DEFAULT_FALLBACK_ENV_FILES)

    for path in candidate_files:
        if creds["FEISHU_APP_ID"] and creds["FEISHU_APP_SECRET"] and creds["FEISHU_RECEIVE_ID"]:
            break
        file_values = _parse_dotenv_file(path)
        for key in needed:
            if not creds[key] and file_values.get(key):
                creds[key] = file_values[key].strip()

    missing = [
        k for k in ("FEISHU_APP_ID", "FEISHU_APP_SECRET", "FEISHU_RECEIVE_ID") if not creds[k]
    ]
    if missing:
        raise RuntimeError(f"Missing Feishu credentials: {', '.join(missing)}")

    if not creds["FEISHU_RECEIVE_ID_TYPE"]:
        creds["FEISHU_RECEIVE_ID_TYPE"] = infer_receive_id_type(creds["FEISHU_RECEIVE_ID"])

    return creds


def _fmt_tokens(value: float | int) -> str:
    n = float(value)
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return f"{int(round(n))}"


def _append_usage_lines(
    lines: list[str],
    usage: Mapping[str, Any] | None,
    *,
    label_prefix: str = "",
    expected_total: int | None = None,
) -> None:
    if not isinstance(usage, Mapping):
        return
    tracked = int(usage.get("tracked_videos") or 0)
    if tracked <= 0:
        if expected_total is not None:
            lines.append(f"• {label_prefix}Token / 费用：暂无统计记录（历史已完成影片无 token 明细）")
        return

    total_tok = int(usage.get("total_tokens") or 0)
    miss_tok = int(usage.get("cache_miss_tokens") or 0)
    hit_tok = int(usage.get("cache_hit_tokens") or 0)
    out_tok = int(usage.get("output_tokens") or 0)
    hit_rate = float(usage.get("cache_hit_rate") or 0.0) * 100.0
    total_cost = float(usage.get("total_cost_cny") or 0.0)
    avg_tok = float(usage.get("avg_tokens_per_video") or 0.0)
    avg_cost = float(usage.get("avg_cost_cny_per_video") or 0.0)

    if expected_total is not None and expected_total > 0 and tracked < expected_total:
        sample_tag = f"（统计 {tracked}/{expected_total} 部）"
    else:
        sample_tag = f"（共 {tracked} 部）"

    lines.append(
        f"• {label_prefix}Token 消耗{sample_tag}：总计 {_fmt_tokens(total_tok)}"
        f"（Read {_fmt_tokens(miss_tok)} / Cached {_fmt_tokens(hit_tok)} / Output {_fmt_tokens(out_tok)}"
        f"，缓存命中率 {hit_rate:.1f}%）"
    )
    lines.append(
        f"• {label_prefix}翻译费用（人民币）：总计 ¥{total_cost:.4f} | "
        f"片均 ¥{avg_cost:.4f} / 片均 {_fmt_tokens(avg_tok)} tokens"
    )


def _render_progress_bar(ratio: float, *, width: int = 10) -> str:
    clamped = max(0.0, min(1.0, float(ratio)))
    filled = max(0, min(width, int(round(clamped * width))))
    return "▰" * filled + "▱" * (width - filled)


def _render_watermark_bar(
    current: float,
    hi: float,
    lo: float,
    *,
    width: int = 10,
) -> str:
    ratio = (current / hi) if hi > 0 else 0.0
    cells = _render_progress_bar(ratio, width=width)
    if 0 < lo < hi:
        notch = max(1, min(width - 1, int(round((lo / hi) * width))))
        return f"{cells[:notch]}┆{cells[notch:]}"
    return cells


def _append_common_status_lines(lines: list[str], payload: Mapping[str, Any]) -> None:
    is_asr_only = str(payload.get("pipeline_role") or "") == "asr"
    progress = payload.get("overall_progress")
    pool = payload.get("pool_status")
    if isinstance(progress, Mapping):
        done_act = int(progress.get("completed_actresses") or 0)
        tot_act = int(progress.get("total_actresses") or 0)
        asr_tot = int(progress.get("asr_done_total") or 0)
        wb_tot = int(progress.get("written_back") or 0)
        fail_tot = int(progress.get("failed_total") or 0)

        has_pipeline_breakdown = "total_videos" in progress
        if has_pipeline_breakdown:
            total_vids = int(progress.get("total_videos") or 0)
            pend_pull = int(progress.get("pending_pull") or 0)
            staged_cnt = int(progress.get("staged") or 0)
            pend_tx = int(progress.get("pending_translate") or 0)
            pend_wb = int(progress.get("pending_writeback") or 0)
            ratio = (asr_tot / total_vids) if total_vids > 0 else 0.0
            bar = _render_progress_bar(ratio, width=10)
            pct = ratio * 100.0
            lines.append(
                f"• 总体进度：{bar} {pct:.1f}% {asr_tot}/{total_vids} 已转录，女优 {done_act}/{tot_act}"
            )
            if is_asr_only:
                lines.append(
                    f"• 流水线态：待拉取 {pend_pull} → 待转录 {staged_cnt} "
                    f"→ 待回写 {pend_wb} → 已回写 {wb_tot}（失败 {fail_tot}）"
                )
            else:
                lines.append(
                    f"• 流水线态：待拉取 {pend_pull} → 待转录 {staged_cnt} → 待翻译 {pend_tx} "
                    f"→ 待回写 {pend_wb} → 已回写 {wb_tot}（失败 {fail_tot}）"
                )
        else:
            lines.append(
                f"• 总体进度：{asr_tot} 已转录 / 已回写 {wb_tot}，失败 {fail_tot}，女优 {done_act}/{tot_act}"
            )

    if isinstance(pool, Mapping):
        staged_h = float(pool.get("staged_hours") or 0.0)
        hi_h = float(pool.get("hi_watermark_hours") or 300.0)
        lo_h = float(pool.get("lo_watermark_hours") or 150.0)
        wm_bar = _render_watermark_bar(staged_h, hi_h, lo_h, width=10)
        flags: list[str] = []
        if pool.get("quiet_active"):
            flags.append("夜间静音")
        if not is_asr_only and pool.get("peak_active"):
            flags.append("高峰缓翻")
        flag_str = f"（{'·'.join(flags)}）" if flags else ""
        lines.append(
            f"• 当前音频水位：{wm_bar} {staged_h:.1f}h / {hi_h:.0f}h{flag_str}"
        )

    upcoming = payload.get("upcoming_actresses")
    if isinstance(upcoming, list) and upcoming:
        eff_speed = float(payload.get("effective_asr_speed") or 0.0)
        speed_label = f"（按实测 {eff_speed:.1f}x 估算）" if eff_speed > 0 else ""
        lines.append(f"• 后续待处理女优 Top {len(upcoming)}{speed_label}：")
        for idx, item in enumerate(upcoming, start=1):
            name = str(item.get("actress") or "未知")
            total_h = item.get("total_hours")
            rem_h = item.get("remaining_hours")
            eta = item.get("eta")
            eta_h = item.get("eta_hours")

            if total_h is not None and rem_h is not None and float(rem_h) <= 0.01:
                dur_part = f"总 {float(total_h):.1f}h"
                eta_part = "已转录完（待下轮拉取顺带回写）"
            else:
                if total_h is not None and rem_h is not None and abs(float(total_h) - float(rem_h)) > 0.2:
                    dur_part = f"总 {float(total_h):.1f}h（剩 {float(rem_h):.1f}h）"
                elif total_h is not None:
                    dur_part = f"总 {float(total_h):.1f}h"
                else:
                    dur_part = "时长待扫描"

                if eta:
                    eta_short = str(eta)[5:] if len(str(eta)) >= 16 else str(eta)
                    eta_part = (
                        f"预计 {eta_short}（约 {float(eta_h):.1f}h 后）"
                        if eta_h is not None
                        else f"预计 {eta_short}"
                    )
                else:
                    eta_part = "ETA 待估算"

            lines.append(f"  {idx}. {name} — {dur_part}，{eta_part}")


def _format_translate_report(payload: Mapping[str, Any]) -> str:
    """Formatter for decoupled translation batch daemon events."""
    event = str(payload.get("event") or "tx_progress_milestone")
    is_sample = bool(payload.get("is_sample"))
    detail = payload.get("detail") if isinstance(payload.get("detail"), Mapping) else {}
    prog = payload.get("tx_progress") if isinstance(payload.get("tx_progress"), Mapping) else {}
    acct = payload.get("tx_accounting") if isinstance(payload.get("tx_accounting"), Mapping) else {}
    quota = payload.get("quota") if isinstance(payload.get("quota"), Mapping) else {}
    prefix = "[WhisperJAV 翻译预览]" if is_sample else "[WhisperJAV 翻译]"
    lines: list[str] = []

    if event == "tx_pull_completed":
        pulled = int(detail.get("pulled_count") or 0)
        upg = int(detail.get("upgrade_count") or 0)
        acts = detail.get("actresses") or []
        reason = str(detail.get("reason") or "")
        lines.append(f"📥 {prefix} NAS 批次读取完成（+{pulled} 部）")
        upg_part = f"（含升级旧 DeepSeek {upg} 部）" if upg else ""
        act_part = f" | 目录：{', '.join(str(a) for a in acts)}" if acts else ""
        lines.append(f"• 本批拉取：共 {pulled} 部{upg_part}{act_part}")
        if reason:
            lines.append(f"• 触发方式：{reason}")
    elif event == "tx_writeback_completed":
        wb = int(detail.get("written_count") or 0)
        upg = int(detail.get("upgrade_count") or 0)
        acts = detail.get("actresses") or []
        lines.append(f"📤 {prefix} 批次写回 NAS 完成（+{wb} 部）")
        upg_part = f"（含覆盖备份 DeepSeek {upg} 部）" if upg else ""
        act_part = f" | 目录：{', '.join(str(a) for a in acts)}" if acts else ""
        lines.append(f"• 本批写回：共 {wb} 部{upg_part}{act_part}")
    elif event == "tx_actress_complete":
        actress = str(detail.get("actress") or "未知目录")
        wb = int(detail.get("written_back") or 0)
        new_wb = int(detail.get("new_written") or wb)
        failed = int(detail.get("failed") or 0)
        elapsed_s = float(detail.get("total_elapsed_sec") or 0.0)
        nom_cny = float(detail.get("nominal_cny") or 0.0)
        badge = "⚠️" if failed else "✅"
        lines.append(f"{badge} {prefix} 女优中文字幕写回完成：{actress}")
        lines.append(f"• 完成概况：累计写回 {wb} 部（本批 +{new_wb}）| 失败 {failed} 部 | 耗时 {elapsed_s / 60:.1f}m")
        if nom_cny > 0:
            lines.append(f"• 名义刊例价参考：¥{nom_cny:.4f}（实际走订阅额度）")
        errs = list(detail.get("errors") or [])
        if errs:
            lines.append("• 报错详情：")
            for idx, e in enumerate(errs[:MAX_ERRORS_IN_MESSAGE], 1):
                lines.append(f"  {idx}. {e.get('video')}: {str(e.get('error') or '')[:MAX_ERROR_TEXT_LEN]}")
    elif event == "tx_quota_pause":
        is_weekly = bool(detail.get("is_weekly"))
        label = "周限额" if is_weekly else "5 小时限额"
        resume_at = str(detail.get("resume_at") or "待检测")
        wait_m = detail.get("wait_minutes")
        wait_part = f"（约 {float(wait_m):.0f} 分钟后）" if wait_m is not None else ""
        lines.append(f"⏳ {prefix} 触及{label}保护，自动暂停等待重置")
        lines.append(f"• 自动恢复：预计 {resume_at} 检查重置并续翻{wait_part}")
        if detail.get("reason"):
            lines.append(f"• 触发原因：{str(detail['reason'])[:180]}")
    elif event == "tx_quota_resume":
        lines.append(f"▶️ {prefix} 5 小时限额已重置，自动恢复翻译")
    elif event == "tx_quiet_pause":
        resume_at = str(detail.get("resume_at") or "次日 09:00")
        staged_n = int(detail.get("staged_for_night") or prog.get("staged") or 0)
        lines.append(f"🌙 {prefix} 进入夜间静音期，停止读写 NAS")
        lines.append(f"• 离线续翻：本地已备妥 {staged_n} 部夜间连续翻译，预计 {resume_at} 恢复批量写回")
    elif event == "tx_quiet_resume":
        pwb = int(detail.get("pending_writeback") or prog.get("pending_writeback") or 0)
        lines.append(f"☀️ {prefix} 夜间静音期结束，恢复 NAS 读写")
        lines.append(f"• 待写回队列：立即将夜间翻完的 {pwb} 部批量写回 NAS 并拉取新批次")
    elif event == "tx_progress_milestone":
        done_n = int(detail.get("completed_since_last") or 0)
        lines.append(f"💓 {prefix} 阶段进度播报（新翻完 +{done_n} 部）")
        last_vid = detail.get("last_video")
        last_act = detail.get("last_actress")
        if last_vid:
            who = f"{last_act} / {last_vid}" if last_act else str(last_vid)
            lines.append(f"• 最新完成：{who}")
    else:
        lines.append(f"💓 {prefix} 状态更新（{event}）")

    if prog:
        staged = int(prog.get("staged") or 0)
        pwb = int(prog.get("pending_writeback") or 0)
        wb = int(prog.get("written_back") or 0)
        fail = int(prog.get("failed") or 0)
        q_flag = "（夜间静音）" if prog.get("quiet_active") else ""
        lines.append(
            f"• 翻译队列{q_flag}：本地待翻 {staged} → 待写回 {pwb} → 已写回 {wb}（失败 {fail}）"
        )
    if quota:
        fh = quota.get("five_hour_pct")
        fh_r = quota.get("five_hour_reset") or ""
        wk = quota.get("weekly_pct")
        q_parts: list[str] = []
        if fh is not None:
            q_parts.append(f"5h 剩余 {fh}%{f'（重置 {fh_r}）' if fh_r else ''}")
        if wk is not None:
            q_parts.append(f"周剩余 {wk}%")
        if q_parts:
            lines.append(f"• 官方额度：{' | '.join(q_parts)}")
    if acct and int(acct.get("tracked_videos") or 0) > 0:
        n_v = int(acct["tracked_videos"])
        hit = float(acct.get("cache_hit_pct") or 0.0)
        nom_cny = float(acct.get("nominal_cny") or 0.0)
        model_tag = str(payload.get("model") or "")
        lines.append(
            f"• 累计参考（{n_v} 部 | {model_tag}）：缓存命中 {hit:.1f}% | 名义刊例价参考 ¥{nom_cny:.4f}"
        )
    ts = payload.get("timestamp")
    if ts:
        lines.append(f"• 心跳时间：{ts}")
    return "\n".join(lines)


def format_heartbeat_report(payload: Mapping[str, Any]) -> str:
    """Unified formatter for all WhisperJAV ASR & Translation heartbeat events."""
    if str(payload.get("pipeline_role") or "") == "translate" or str(payload.get("event") or "").startswith("tx_"):
        return _format_translate_report(payload)

    is_asr_only = str(payload.get("pipeline_role") or "") == "asr"
    event = str(payload.get("event") or "actress_complete")
    is_sample = bool(payload.get("is_sample"))
    detail = payload.get("detail") if isinstance(payload.get("detail"), Mapping) else {}
    lines: list[str] = []

    if event == "actress_complete":
        actress = str(payload.get("actress") or "未知目录")
        counts = payload.get("counts") or {}
        written_back = int(counts.get("written_back", 0))
        no_subtitles = int(counts.get("completed_no_subtitles", 0))
        failed_asr = int(counts.get("failed_asr", 0))
        failed_tx = int(counts.get("failed_translation", 0))
        stage_errors = int(counts.get("stage_errors", 0))
        skipped_existing = int(counts.get("skipped_existing", 0))
        skipped_other = int(counts.get("skipped_other", 0))

        errors = list(payload.get("errors") or [])
        total_failures = failed_asr + failed_tx + stage_errors
        has_errors = total_failures > 0 or bool(errors)
        badge = "🧪" if is_sample else ("⚠️" if has_errors else "✅")
        if is_asr_only:
            title_prefix = "[WhisperJAV ASR 预览] " if is_sample else "[WhisperJAV ASR] "
            done_verb = "女优双 ASR 日文回写完成"
        else:
            title_prefix = "[WhisperJAV 模板预览] " if is_sample else "[WhisperJAV] "
            done_verb = "女优字幕回写完成"

        total_video_hours = float(payload.get("total_video_hours", 0.0))
        total_asr_seconds = float(payload.get("total_asr_seconds", 0.0))
        total_tx_seconds = float(payload.get("total_translation_seconds", 0.0))

        lines.append(f"{badge} {title_prefix}{done_verb}：{actress}")
        lines.append(
            f"• 完成概况：回写成功 {written_back} 部"
            + (f"（含空字幕 {no_subtitles} 部）" if no_subtitles else "")
            + (f" | 失败 {total_failures} 部" if total_failures else " | 失败 0 部")
        )
        if skipped_existing or skipped_other:
            skip_parts: list[str] = []
            if skipped_existing:
                skip_parts.append(f"已有字幕 {skipped_existing}")
            if skipped_other:
                skip_parts.append(f"其他跳过 {skipped_other}")
            lines.append(f"• 跳过：{' / '.join(skip_parts)}")
        if total_failures:
            fail_parts: list[str] = []
            if failed_asr:
                fail_parts.append(f"ASR失败 {failed_asr}")
            if failed_tx:
                fail_parts.append(f"翻译失败 {failed_tx}")
            if stage_errors:
                fail_parts.append(f"抽音失败 {stage_errors}")
            lines.append(f"• 失败分布：{' / '.join(fail_parts)}")
        if total_video_hours > 0 or total_asr_seconds > 0:
            speed_text = ""
            if total_video_hours > 0 and total_asr_seconds > 0:
                speed = (total_video_hours * 3600.0) / total_asr_seconds
                speed_text = f"，ASR 均速 {speed:.2f}x"
            if is_asr_only:
                lines.append(
                    f"• 耗时统计：片长 {total_video_hours:.2f}h，ASR {total_asr_seconds / 60:.1f}m{speed_text}"
                )
            else:
                lines.append(
                    f"• 耗时统计：片长 {total_video_hours:.2f}h，"
                    f"ASR {total_asr_seconds / 60:.1f}m，"
                    f"翻译 {total_tx_seconds / 60:.1f}m{speed_text}"
                )

        if not is_asr_only:
            _append_usage_lines(
                lines,
                payload.get("usage"),
                expected_total=max(0, written_back - no_subtitles),
            )
        _append_common_status_lines(lines, payload)

        ts = payload.get("completed_at") or payload.get("timestamp")
        if ts:
            lines.append(f"• 完成时间：{ts}")

        if errors:
            lines.append("• 报错详情：")
            for idx, err_item in enumerate(errors[:MAX_ERRORS_IN_MESSAGE], start=1):
                video = str(err_item.get("video") or "unknown")
                stage = str(err_item.get("stage") or "error")
                detail_txt = str(err_item.get("error") or "").replace("\n", " ").strip()
                if len(detail_txt) > MAX_ERROR_TEXT_LEN:
                    detail_txt = detail_txt[: MAX_ERROR_TEXT_LEN - 3] + "..."
                lines.append(f"  {idx}. [{stage}] {video}: {detail_txt}")
            if len(errors) > MAX_ERRORS_IN_MESSAGE:
                lines.append(f"  ... 另有 {len(errors) - MAX_ERRORS_IN_MESSAGE} 条报错已省略")
        else:
            lines.append("• 报错信息：无")
        return "\n".join(lines)

    # Other unified heartbeat events
    if is_asr_only:
        prefix = "[WhisperJAV ASR 心跳预览]" if is_sample else "[WhisperJAV ASR 心跳]"
    else:
        prefix = "[WhisperJAV 心跳预览]" if is_sample else "[WhisperJAV 心跳]"
    if event == "pull_started":
        lines.append(f"📥 {prefix} 唤醒 NAS 开始拉取音频")
        before_h = detail.get("buffered_before_hours")
        target_h = detail.get("target_hours")
        start_act = detail.get("start_actress")
        parts: list[str] = []
        if before_h is not None and target_h is not None:
            parts.append(f"拉取池 {float(before_h):.1f}h → 目标 {float(target_h):.0f}h")
        if start_act:
            parts.append(f"起始目录：{start_act}")
        if parts:
            lines.append(f"• 触发原因：{' | '.join(parts)}")
    elif event == "pull_completed":
        lines.append(f"📦 {prefix} NAS 拉取与结果回写完成")
        pulled_n = int(detail.get("pulled_count") or 0)
        pulled_h = float(detail.get("pulled_hours") or 0.0)
        pull_s = float(detail.get("pull_seconds") or 0.0)
        wb_n = int(detail.get("written_back_count") or 0)
        quiet_cut = "（因进入夜间静音提前收尾）" if detail.get("stopped_by_quiet") else ""
        lines.append(
            f"• 本轮结果：拉取 {pulled_n} 部（+{pulled_h:.1f}h，耗时 {pull_s / 60:.1f}m）"
            f"| 顺带回写 NAS {wb_n} 部{quiet_cut}"
        )
    elif event == "quiet_pause":
        lines.append(f"🌙 {prefix} 进入夜间静音期，暂停 NAS 拉取")
        resume_at = detail.get("resume_at") or "次日 09:00"
        wait_h = detail.get("wait_hours")
        runway_h = detail.get("runway_hours")
        wait_part = f"（约 {float(wait_h):.1f}h 后）" if wait_h is not None else ""
        runway_part = f" | 当前本地缓存预计续航 {float(runway_h):.1f}h" if runway_h is not None else ""
        lines.append(f"• 静音策略：预计 {resume_at} 恢复 NAS 访问{wait_part}{runway_part}")
    elif event == "peak_pause":
        lines.append(f"⏸️ {prefix} DeepSeek 高峰期暂停翻译请求")
        resume_at = detail.get("resume_at") or "下个闲时"
        wait_m = detail.get("wait_minutes")
        wait_part = f"（约 {float(wait_m):.0f} 分钟后）" if wait_m is not None else ""
        lines.append(f"• 调度策略：ASR 继续 24/7 运行，新翻译暂存至 {resume_at} 闲时半价提交{wait_part}")
    elif event == "offpeak_resume":
        lines.append(f"▶️ {prefix} DeepSeek 闲时恢复半价翻译")
        dispatched = int(detail.get("dispatched_count") or 0)
        lines.append(f"• 调度恢复：已立即并发派发 {dispatched} 部待翻译字幕至后台翻译池")
    elif event == "progress_milestone":
        done_n = int(detail.get("completed_since_last") or 0)
        lines.append(f"💓 {prefix} 阶段进度播报（距上次心跳新完成 +{done_n} 部）")
        last_vid = detail.get("last_video")
        last_act = detail.get("last_actress")
        if last_vid:
            who = f"{last_act} / {last_vid}" if last_act else str(last_vid)
            lines.append(f"• 最新完成：{who}")
    else:
        lines.append(f"💓 {prefix} 状态更新（{event}）")

    if not is_asr_only:
        _append_usage_lines(lines, payload.get("overall_usage"), label_prefix="累计")
    _append_common_status_lines(lines, payload)

    ts = payload.get("timestamp") or payload.get("completed_at")
    if ts:
        lines.append(f"• 心跳时间：{ts}")

    return "\n".join(lines)


# Backward-compatible alias
format_actress_report = format_heartbeat_report


def _post_json(
    url: str,
    payload: Mapping[str, Any],
    *,
    headers: Mapping[str, str] | None = None,
    timeout: float = 20.0,
) -> dict[str, Any]:
    req_headers = {"Content-Type": "application/json; charset=utf-8"}
    if headers:
        req_headers.update(headers)
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=req_headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Feishu HTTP {exc.code}: {err_body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Feishu network error: {exc.reason}") from exc

    parsed = json.loads(body)
    if parsed.get("code", 0) != 0:
        raise RuntimeError(f"Feishu API error code={parsed.get('code')}: {parsed.get('msg')}")
    return parsed


def fetch_tenant_access_token(app_id: str, app_secret: str, *, timeout: float = 20.0) -> str:
    resp = _post_json(
        FEISHU_TOKEN_URL,
        {"app_id": app_id, "app_secret": app_secret},
        timeout=timeout,
    )
    token = resp.get("tenant_access_token")
    if not token:
        raise RuntimeError("Feishu auth response missing tenant_access_token")
    return str(token)


def send_feishu_text(
    text: str,
    *,
    creds: Mapping[str, str] | None = None,
    env: Mapping[str, str] | None = None,
    env_file: Path | None = None,
    timeout: float = 20.0,
) -> dict[str, Any]:
    resolved = dict(creds) if creds is not None else load_feishu_credentials(env, env_file=env_file)
    token = fetch_tenant_access_token(
        resolved["FEISHU_APP_ID"],
        resolved["FEISHU_APP_SECRET"],
        timeout=timeout,
    )
    query = urllib.parse.urlencode({"receive_id_type": resolved["FEISHU_RECEIVE_ID_TYPE"]})
    url = f"{FEISHU_MESSAGE_URL}?{query}"
    return _post_json(
        url,
        {
            "receive_id": resolved["FEISHU_RECEIVE_ID"],
            "msg_type": "text",
            "content": json.dumps({"text": text}, ensure_ascii=False),
        },
        headers={"Authorization": f"Bearer {token}"},
        timeout=timeout,
    )


def build_sample_preview_payload() -> dict[str, Any]:
    now_str = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S")
    return {
        "event": "actress_complete",
        "is_sample": True,
        "actress": "未歩なな（示例数据）",
        "root": "/mnt/AdultArchive/AV/未歩なな",
        "completed_at": now_str,
        "timestamp": now_str,
        "counts": {
            "written_back": 21,
            "completed_no_subtitles": 0,
            "failed_asr": 0,
            "failed_translation": 0,
            "stage_errors": 0,
            "skipped_existing": 24,
            "skipped_other": 0,
        },
        "total_video_hours": 50.06,
        "total_asr_seconds": 15640.0,
        "total_translation_seconds": 2180.0,
        "usage": {
            "tracked_videos": 21,
            "prompt_tokens": 1_050_000,
            "cache_miss_tokens": 210_000,
            "cache_hit_tokens": 840_000,
            "output_tokens": 273_000,
            "total_tokens": 1_323_000,
            "cache_hit_rate": 0.80,
            "total_cost_cny": 1.3188,
            "avg_tokens_per_video": 63_000.0,
            "avg_cost_cny_per_video": 0.0628,
        },
        "pool_status": {
            "staged_hours": 268.4,
            "hi_watermark_hours": 300.0,
            "lo_watermark_hours": 150.0,
            "pending_translate_count": 4,
            "pending_writeback_count": 0,
        },
        "effective_asr_speed": 11.5,
        "upcoming_actresses": [
            {
                "actress": "石川澪",
                "total_hours": 82.82,
                "remaining_hours": 82.82,
                "eta": "2026-12-04 17:45",
                "eta_hours": 7.2,
            },
            {
                "actress": "天神羽衣",
                "total_hours": 46.83,
                "remaining_hours": 46.83,
                "eta": "2026-12-04 21:50",
                "eta_hours": 11.3,
            },
            {
                "actress": "小湊よつ葉",
                "total_hours": 47.71,
                "remaining_hours": 47.71,
                "eta": "2026-12-05 02:00",
                "eta_hours": 15.4,
            },
        ],
        "errors": [],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Send WhisperJAV unified heartbeat & actress completion notifications to Feishu."
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Send a smoke-test message to verify Feishu bot delivery.",
    )
    parser.add_argument(
        "--sample-preview",
        action="store_true",
        help="Send a sample actress completion report showing all new metadata fields.",
    )
    parser.add_argument(
        "--payload-file",
        type=Path,
        default=None,
        help="Path to JSON payload file (defaults to reading JSON from stdin).",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Optional fallback dotenv file containing FEISHU_* credentials.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Format and print the message locally without calling Feishu API.",
    )
    args = parser.parse_args(argv)

    if args.smoke_test:
        now_str = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
        text = (
            "🧪 [WhisperJAV 冒烟测试] 飞书女优回写通知通道连接正常。\n"
            f"• 测试时间：{now_str}\n"
            "• 后续每完成一位女优的 NAS 字幕回写，将自动通过本地 hook 推送完成概括与报错信息。"
        )
    elif args.sample_preview:
        text = format_heartbeat_report(build_sample_preview_payload())
    else:
        raw = (
            args.payload_file.read_text(encoding="utf-8")
            if args.payload_file is not None
            else sys.stdin.read()
        )
        if not raw.strip():
            raise SystemExit("No JSON payload provided on stdin or --payload-file")
        payload = json.loads(raw)
        text = format_heartbeat_report(payload)

    if args.dry_run:
        print(text)
        return 0

    resp = send_feishu_text(text, env_file=args.env_file)
    msg_id = ((resp.get("data") or {}).get("message_id")) or "unknown"
    print(f"[Feishu] 通知发送成功 (message_id={msg_id})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
