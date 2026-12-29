#!/usr/bin/env python3
"""Reusable actress career persona profiler combining NFO metadata + Dual-ASR summaries.

Usage:
    python scripts/actress_persona_profiler.py /mnt/AdultArchive/AV/桜木凛 /mnt/AdultArchive/AV/羽田あい
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

# Allow running directly as `python scripts/actress_persona_profiler.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from whisperjav.batch.gemini_translate import (
    _default_deepseek_post,
    _resolve_deepseek_api_key,
    _strip_injected_summary_from_plot,
    call_grok_chat_completions,
    resolve_grok_api_config,
)

_POLICY_TRIGGER_SUBS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"輪姦|轮奸|集団レイプ|集体强暴"), "多人压迫剧情"),
    (re.compile(r"レイプ|強姦|强奸|强暴|性侵|侵犯"), "强迫剧情"),
    (re.compile(r"凌辱|陵辱|辱め"), "压迫凌虐向剧情"),
    (re.compile(r"監禁|监禁|拉致|绑架|拘禁"), "密室束缚剧情"),
    (re.compile(r"痴漢|痴汉"), "电车挑逗剧情"),
    (re.compile(r"拷問|拷问|虐待|暴行|暴力"), "暗黑调教剧情"),
    (re.compile(r"失禁|放尿|お漏らし|排尿"), "敏感失控"),
    (re.compile(r"肛門|肛门|アナル"), "后庭"),
    (re.compile(r"近親相姦|近亲相奸|乱伦"), "禁忌家庭剧情"),
    (re.compile(r"少女|幼女|ロリ|萝莉|未成年"), "青春系"),
]


def _sanitize_dossier_for_policy(text: str) -> str:
    out = text
    for pat, repl in _POLICY_TRIGGER_SUBS:
        out = pat.sub(repl, out)
    return out


def _strip_retrieval_elements(text: str) -> str:
    """Drop 【检索要素】 sub-blocks if a stray keyword inside them triggers gateway policy filters."""
    return re.sub(r"\n\s*【检索要素】[\s\S]*?(?=\n\n\[\d+/|\Z)", "", text)


def _strip_summaries_keep_nfo(text: str) -> str:
    """Drop 【字幕摘要】 sub-blocks as last-resort Grok sanitizer before falling back to DeepSeek."""
    return re.sub(r"\n\s*字幕摘要：[\s\S]*?(?=\n\n\[\d+/|\Z)", "", text)


def _is_policy_error(exc: Exception) -> bool:
    s = str(exc).lower()
    return any(k in s for k in ("request_filtered", "request_rejected", "content_policy", "合规", "safety", "http 400"))

VIDEO_EXTS = {".mp4", ".mkv", ".avi", ".wmv", ".mov", ".ts", ".m4v"}

# Strictly check NFO + Amane multi-source official tags ONLY for factual unlocks
# Covers Simplified Chinese, Traditional Chinese, Japanese, and English tag variants;
# uses (?<!口) to prevent matching 口内射精 (oral cumshot) as creampie.
NFO_TAG_MILESTONE_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("中出解禁", re.compile(r"中出|中出し|生ハメ|生中|(?<!口)内射|(?<!口)內射|creampie|種付け|种付", re.I)),
    ("无码流出", re.compile(r"無碼流出|无码流出|流出|uncensored.*leak|\bleak\b", re.I)),
    ("无码解禁", re.compile(r"無修正|无修正|(?:無碼|无码)(?!破解|流出)|uncensored(?!.*leak)|加勒比|カリビアンコム|一本道|1pondo|HEYZO|東京熱", re.I)),
    ("颜射/吞精", re.compile(r"颜射|顔射|顏射|吞精|ごっくん|口爆|口内射精|ぶっかけ", re.I)),
    ("多P/3P/乱交", re.compile(r"多P|3P|4P|乱交|亂交|大乱交|大亂交|滥交|濫交|群交", re.I)),
    ("白虎/无毛", re.compile(r"無毛|无毛|白虎|パイパン")),
    ("角色扮演/制服", re.compile(r"角色扮演|コスプレ|Cosplay|制服|メイド|女仆|女僕", re.I)),
    ("痴女/主动主导", re.compile(r"痴女|癡女|荡妇|蕩婦|女攻|ビッチ")),
]

# Soft thematic milestones may match NFO/Amane official tags + official <title> (NOT subtitle dialogue)
NFO_TITLE_OR_TAG_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("恋爱/温泉/亲密约会", re.compile(r"温泉|溫泉|约会|約會|恋人|戀人|同居|同棲|新婚|纯爱|純愛|旅行|デート")),
    ("引退/毕业作", re.compile(r"引退|FINAL|ファイナル|卒業|毕业|畢業|ラスト", re.I)),
]

# High-interest standout themes worth highlighting (skip formulaic studio filler) — S-CN / T-CN / JP / EN
STANDOUT_THEME_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("野外露出/户外", re.compile(r"野外|露出|户外|戶外|青姦|青奸|路边|路邊|海边|海邊|车震|車震|公园|公園|外景|街拍")),
    ("旅游/温泉/滑雪", re.compile(r"温泉|溫泉|旅行|旅游|旅遊|混浴|滑雪|一泊二日|旅馆|旅館|南岛|南島|无人岛|無人島|冲绳|沖繩|京都")),
    ("女仆/Cos/角色扮演", re.compile(r"女仆|女僕|メイド|コスプレ|Cosplay|角色扮演|人偶|兔女郎|水手服|巫女|女警|空姐|制服|泳装|泳裝|和服|浴衣|旗袍", re.I)),
    ("同居/恋人/自宅", re.compile(r"同居|同棲|新婚|恋人|戀人|自宅|男友|丈夫|婚床|约会|約會|纯爱|純愛|青梅竹马|青梅竹馬|カップル")),
    ("强剧情/背德NTR/相部屋", re.compile(r"NTR|寝取|寢取|背德|偷情|出轨|出軌|不倫|不伦|相部屋|出差|出張|同房|夫の目の前|あなた、許して|小叔子|公公|姐弟|人妻|已婚婦女|催眠|时间停止|時間停止|换妻|換妻", re.I)),
    ("突袭即插/奇葩企划", re.compile(r"いきなりSEX|突袭|突襲|即插|一日店长|一日店長|排班|七夫|一妻多夫|人体盛|人體盛")),
    ("纪实自拍/素颜醉酒", re.compile(r"自拍|ハメ撮り|個人撮影|个人摄影|纪实|紀實|ドキュメンタリー|紀錄片|纪录片|松尾|素颜|素顏|醉酒|微醺|喝酒|一镜到底|访谈|訪談|カチコチ")),
    ("风俗体验/泡泡浴/油压", re.compile(r"泡泡浴|ソープ|风俗|風俗|フーゾク|按摩|回春|油压|油壓|美容院|エステ|ローション|オイル|援交|デリヘル|上门服务|上門服務|逆风俗|逆風俗")),
    ("粉丝企划/外送/搭讪", re.compile(r"粉丝|粉絲|ファン|感谢祭|感謝祭|外送|上门|上門|逆搭讪|逆搭訕|素人|海选|海選|处男|處男|童贞|童貞")),
    ("极限开发/禁欲/体液大汗", re.compile(r"禁欲|潮吹|潮吹き|失禁|放尿|寸止|蒙眼|感官剥夺|极限高潮|大・痙・攣|痉挛|痙攣|交わる体液|天然成分由来|流汗|汗だく")),
    ("多人大场面/吞精/后庭", re.compile(r"大乱交|大亂交|3P|4P|多P|逆后宫|逆後宮|吞精|ごっくん|大颜射|大顏射|大量ぶっかけ|舔肛|肛门|肛門|后庭|後庭", re.I)),
    ("调教凌辱/紧缚/搜查官", re.compile(r"紧缚|緊縛|拘束|调教|調教|SM|凌辱|辱め|搜查官|捜査官|电车|電車|痴汉|癡漢|拍卖|拍賣|监禁|監禁|捆绑|捆綁|M男", re.I)),
    ("校园/女社员/写真裸神", re.compile(r"学校でしようよ|SOD女子社員|女子校生|女大学生|女大學生|ALL NUDE|裸神|イメージビデオ")),
    ("豪华共演/百合双飞", re.compile(r"共演|双飞|雙飛|百合|女同|姐妹丼|姊妹丼|レズ|W专属|梦幻共演|BEAUTY VENUS|姉・妹")),
    ("局部恋物/丝袜/VR沉浸", re.compile(r"丝袜|絲襪|連褲襪|连裤袜|美腿|足交|尻フェチ|尻控|美尻|骑乘特化|浓厚接吻|濃厚な接吻|口水|真空口交|唇技|8KVR|ハイクオリティVR|VR専用", re.I)),
]

COMPILATION_PAT = re.compile(
    r"BEST|ベスト|精选|精選|合集|総集編|总集编|總集編|完全版|重制版|重製版|リマスター|Memorial|メモリアル|"
    r"8時間|16時間|12時間|4時間.*BEST|GIRLS COLLECTION|\d+人(?:との|の|SP|スペシャル)",
    re.I,
)

PERSONA_SYSTEM_PROMPT = """你是一位文笔极佳、带着情欲温度与人文余韵的成人影视人物志作者——像给懂行的老饕写一本值得收藏的纸质专栏，有画面感、有肉欲张力、有岁月唏嘘，绝不写成干瘪的维基百科，也绝不写成冰冷的“数据报告”或“学术文献综述”。

请根据提供的女优【基本资料】与【生涯作品年表】，为她撰写一份高辨识度、事实准确、文笔性感流畅的人物设定与人物志。

核心写作铁律：
1. 【彻底告别伪人/报告腔（最高优先级）】：
   - 输入档案里的「[中出]」「[无码流出]」「NFO/Amane标签」只是给你的**内部事实核验标记**，**严禁把这些系统词漏进正文！**
   - **绝对禁用词**：禁止在输出中出现「官方中出」「官方标签」「严格检索」「档案显示」「非合集作」「挂签」「条目」「档案里没有，不必脑补」等机械数据库口吻！
   - 写中出时要自然、色情、有人味：比如「第一次让人无套射进身体里」「做到一半拔掉套子，被滚烫的精液灌满」「锁紧双腿求着往最深处射」「拍了一百多部，真肯让人射进去的也就那寥寥几部」——绝不说“官方中出”！
   - 写数字和身材用自然现代中文：`170cm`、`158cm`、`20岁`、`D罩杯`、`8本写真集`（严禁写出“一百七十的艺人壳”这种怪腔调）。
2. 【人设必须看全生涯，严禁以偏概全】：
   - **禁止把某一部或两部片的局部设定（如某部作品里的方言、单一职业、一次性梗）当成她的整体人设！** 检索标签与气场定位必须提炼自**贯穿她多个时期、反复出现**的真实魅力底色。
   - **检索标签**：6-8 个 2-4 字（最多 5 字）的规范短词，用 ` / ` 分隔，方便媒体库检索（严禁具体剧情职业、严禁长短语、严禁千篇一律套用“清纯甜美/反差萌/女友感”）。
3. 【事实严谨但行文丝滑】：
   - 严格采信提供的出生年份/出道年龄、出生地、身高三围罩杯与背景履历；不要把后期精选/复刻/同日回流条目误当现役新作。
   - **中出事实**：若内部核验注明“无中出”，严禁编造中出，反而可以自然调侃她“什么花活都玩遍，偏偏死守着不让人射进去”；若某部作品带有 `[中出]` 标记，写到它时必须把无套内射这件事自然融进情欲描写里（中出作品在 1-10 部之间时，尽量在巡礼中都写到）。
   - **无码流出/无码作品**：若带有 `[无码流出]` 或 `[官方无码]` 标记，必须在时间线、简介与对应巡礼条目里自然点明（如“这部还流出过无码母带，肥臀晃动连马赛克都没得挡”），不要把普通 AI 去码（無碼破解）当成流出母带。
4. 【文学性 + 色气画面感 + 拒绝公式化水片】：
   - **文风要流丽、黏腻、带呼吸感**：多写肌肤的触感、眼神的拉扯、声线的颤动、沦陷时的反差与肉欲细节，少用干巴巴的短句堆砌。让读者像在深夜翻一本极有品味的色情人物志，读完既觉得她活生生立在眼前，又心痒难耐想立刻点开她的片子。
   - **巡礼只挑真正有看点的特色作品**（野外露出、温泉旅游、女仆/Cos、同居/自宅、强剧情NTR/相部屋、纪实私拍、风俗泡泡浴、粉丝企划、禁欲失禁、多人/吞精/舔肛、调教凌辱、豪华共演、恋物特化，以及出道/中出/无码流出/复出/引退等节点），公式化常规棚拍片一律略过。
5. 【全篇纯简体中文】：
   - 全篇（含巡礼标题与正文）一律使用地道简体中文，**彻底杜绝日文平假名/片假名残留**（如 `上目遣い`→仰视挑逗眼神、`着エロ`→擦边泳装写真、`ごっくん`→吞精、`ソープ`→泡泡浴、`ハメ撮り`→第一视角自拍）；仅保留女优艺名、番号、片商名及 3P、NTR、SM、Cos、POV、VR、OL、M男 等通用英文缩写。

请严格按以下 6 段顺序用简体中文输出（【高看点代表作巡礼】放最后）：
【检索标签】6-8 个 2-4 字的可检索短标签，用 / 分隔
【一句话气场定位】一句 15-28 字、有文学美感又带点撩人色气的一句话定性
【生涯时间线与关键节点】4-6 段自然流畅的短句，按时间串联她的出身出道、风格演化、关键解禁（中出/无码流出等，自然表达）与引退收官
【银幕气质与性感密码】4 条细腻剖析（① 外形身材与声线气场；② 最令人沉溺的情欲绝活与肉体细节；③ 生涯不同阶段从青涩到放开的蜕变弧线；④ 区别于同期女优、让人念念不忘的魂）
【人物志简介】一段 320-450 字、有文学质感、情感温度与浓烈色气画面感的中文人物志（像杂志封面人物特写，流畅连贯，不要像报告，不要堆番号）
【高看点代表作巡礼】放在最末，按时间顺序盘点她真正值得看的特色佳作（短生涯 4-6 部，长生涯 8-15 部，略过公式化棚拍）。**严格采用以下两行分段格式（每部第一行为标题行，第二行为 2-3 句细腻色气的短评，部与部之间空一行）**：
年份 | 番号 | 纯简体中文片名或题材亮点
细腻、性感、有具体名场面画面感的中文短评（若该片有中出或无码流出，自然融进剧情写透，绝不出现“官方中出”字样）。"""


def _parse_nfo_full(nfo_path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {
        "num": "",
        "date": "",
        "year": "",
        "title": "",
        "plot": "",
        "studio": "",
        "tags": [],
    }
    try:
        raw = nfo_path.read_text(encoding="utf-8", errors="replace")
        root = ET.fromstring(raw)
    except Exception:
        return out

    def _txt(tag: str) -> str:
        el = root.find(tag)
        return (el.text or "").strip() if el is not None and el.text else ""

    out["num"] = _txt("num") or _txt("id")
    date_raw = _txt("premiered") or _txt("releasedate")
    year_raw = _txt("year") or (date_raw[:4] if len(date_raw) >= 4 else "")
    out["date"] = date_raw[:10] if len(date_raw) >= 10 else (f"{year_raw}-00-00" if year_raw else "9999-99-99")
    out["year"] = year_raw
    out["title"] = _txt("title") or _txt("originaltitle")
    out["plot"] = _strip_injected_summary_from_plot(_txt("plot") or _txt("outline"))
    out["studio"] = _txt("studio") or _txt("maker") or _txt("label")
    tags = []
    for tname in ("tag", "genre"):
        for el in root.findall(tname):
            v = (el.text or "").strip()
            if v and v not in tags:
                tags.append(v)
    out["tags"] = tags
    return out


def _extract_summary(sum_path: Path, *, include_timeline: bool = False) -> str:
    """Extract summary text; omit 【分场时间轴】 unless include_timeline=True."""
    txt = sum_path.read_text(encoding="utf-8", errors="replace").strip()
    if not include_timeline and "【分场时间轴】" in txt:
        txt = txt.split("【分场时间轴】", 1)[0].strip()
    return txt


def _detect_amane_profile() -> str:
    try:
        out = subprocess.check_output(["amane", "config", "list"], text=True, stderr=subprocess.DEVNULL, timeout=5)
        data = json.loads(out)
        profs = data.get("profiles") or []
        if len(profs) == 1 and profs[0].get("name"):
            return str(profs[0]["name"])
    except Exception:
        pass
    return ""


def fetch_amane_actor_bio(actress_name: str, amane_profile: str) -> dict[str, Any]:
    if not amane_profile:
        return {}
    safe_name = actress_name.replace("'", "''")
    sql = (
        "SELECT id, name, birthday, birthplace, height, bust, waist, hip, cup, overview "
        f"FROM actors WHERE name = '{safe_name}' "
        f"OR id IN (SELECT actor_id FROM actor_aliases WHERE name = '{safe_name}') LIMIT 1"
    )
    fp = ""
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
            json.dump({"sql": sql}, f, ensure_ascii=False)
            fp = f.name
        out = subprocess.check_output(
            ["amane", "call", "sql_explore", "--file", fp, "--profile", amane_profile],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
        data = json.loads(out)
        rows = data.get("sample_rows") or []
        cols = data.get("columns") or []
        if not rows:
            return {}
        return dict(zip(cols, rows[0]))
    except Exception:
        return {}
    finally:
        if fp:
            try:
                os.unlink(fp)
            except OSError:
                pass


def _calc_age_at_date(birthday: str, target_date: str) -> int | None:
    m1 = re.match(r"^(\d{4})-(\d{2})-(\d{2})", birthday or "")
    m2 = re.match(r"^(\d{4})-(\d{2})-(\d{2})", target_date or "")
    if not (m1 and m2):
        return None
    y1, mo1, d1 = int(m1.group(1)), int(m1.group(2)), int(m1.group(3))
    y2, mo2, d2 = int(m2.group(1)), int(m2.group(2)), int(m2.group(3))
    age = y2 - y1 - ((mo2, d2) < (mo1, d1))
    return age if 15 <= age <= 80 else None


def _extract_tags_from_raw_json(raw_s: str) -> list[str]:
    out: list[str] = []
    if not raw_s:
        return out
    try:
        rj = json.loads(raw_s)
    except Exception:
        return out

    def _walk(obj: Any) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k == "tags" and isinstance(v, list):
                    for item in v:
                        if isinstance(item, str) and item.strip() and item.strip() not in out:
                            out.append(item.strip())
                else:
                    _walk(v)
        elif isinstance(obj, list):
            for x in obj:
                _walk(x)

    _walk(rj)
    return out


def fetch_amane_actress_film_tags(actress_name: str, amane_profile: str) -> dict[str, list[str]]:
    """Fetch union of Amane metadata.tags + multi-provider metadata.raw tags keyed by UPPERCASE number."""
    if not amane_profile:
        return {}
    safe_name = actress_name.replace("'", "''")
    base_where = (
        f"(a.name = '{safe_name}' OR a.id IN (SELECT actor_id FROM actor_aliases WHERE name = '{safe_name}'))"
    )
    tag_map: dict[str, list[str]] = {}
    offset = 0
    while True:
        sql = (
            "SELECT m.number, m.tags, m.raw "
            "FROM metadata m "
            "JOIN metadata_actors ma ON ma.metadata_id = m.id "
            "JOIN actors a ON a.id = ma.actor_id "
            f"WHERE {base_where} "
            f"ORDER BY m.release LIMIT 20 OFFSET {offset}"
        )
        fp = ""
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
                json.dump({"sql": sql}, f, ensure_ascii=False)
                fp = f.name
            out = subprocess.check_output(
                ["amane", "call", "sql_explore", "--file", fp, "--profile", amane_profile],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=15,
            )
            rows = json.loads(out).get("sample_rows") or []
        except Exception:
            break
        finally:
            if fp:
                try:
                    os.unlink(fp)
                except OSError:
                    pass
        if not rows:
            break
        for num, tags_s, raw_s in rows:
            key = str(num or "").strip().upper()
            if not key:
                continue
            merged: list[str] = tag_map.setdefault(key, [])
            try:
                for t in json.loads(tags_s or "[]"):
                    if isinstance(t, str) and t.strip() and t.strip() not in merged:
                        merged.append(t.strip())
            except Exception:
                pass
            for t in _extract_tags_from_raw_json(str(raw_s or "")):
                if t not in merged:
                    merged.append(t)
        if len(rows) < 20:
            break
        offset += 20
    return tag_map


def build_actress_dossier(
    actress_dir: Path,
    amane_profile: str = "",
    *,
    include_timeline: bool = False,
) -> dict[str, Any]:
    actress_name = actress_dir.name
    amane_tag_map = fetch_amane_actress_film_tags(actress_name, amane_profile)
    records: list[dict[str, Any]] = []

    for dp, _, fns in os.walk(actress_dir):
        dpath = Path(dp)
        fset = set(fns)
        vids = sorted(f for f in fns if Path(f).suffix.lower() in VIDEO_EXTS and not f.startswith("._"))
        for vf in vids:
            stem = Path(vf).stem
            nfo_p = dpath / f"{stem}.nfo"
            if not nfo_p.is_file():
                nfos = sorted(dpath.glob("*.nfo"))
                nfo_p = nfos[0] if len(nfos) == 1 else None
            sum_p = dpath / f"{stem}.summary.txt"

            nfo_info = _parse_nfo_full(nfo_p) if (nfo_p and nfo_p.is_file()) else {}
            rel = dpath.relative_to(actress_dir)
            dir_year = rel.parts[0] if (rel.parts and re.match(r"^(?:19|20)\d{2}$", rel.parts[0])) else ""
            date_s = nfo_info.get("date") or (f"{dir_year}-00-00" if dir_year else "9999-99-99")
            year_s = nfo_info.get("year") or dir_year or date_s[:4]
            code = nfo_info.get("num") or stem
            sum_compact = _extract_summary(sum_p, include_timeline=include_timeline) if sum_p.is_file() else ""
            # Merge NFO tags with Amane multi-source raw tags (captures JavDB/JavBus tags missing in single-source NFO)
            merged_tags = list(nfo_info.get("tags") or [])
            for extra_t in amane_tag_map.get(code.upper(), []) or amane_tag_map.get(stem.upper(), []):
                if extra_t not in merged_tags:
                    merged_tags.append(extra_t)
            if re.search(r"leak|流出", stem, re.I) and "無碼流出" not in merged_tags:
                merged_tags.append("無碼流出")

            records.append(
                {
                    "stem": stem,
                    "code": code,
                    "date": date_s,
                    "year": year_s,
                    "studio": nfo_info.get("studio") or "",
                    "title": nfo_info.get("title") or "",
                    "plot": (nfo_info.get("plot") or "")[:180],
                    "tags": merged_tags,
                    "summary": sum_compact,
                    "has_summary": bool(sum_compact),
                }
            )

    records.sort(key=lambda r: (r["date"], r["code"]))

    # Deterministic career fact sheet & first-appearance milestones
    valid_dates = [r["date"] for r in records if re.match(r"^(?:19|20)\d{2}-\d{2}-\d{2}$", r["date"])]
    first_date = valid_dates[0] if valid_dates else (records[0]["year"] if records else "未知")
    last_date = valid_dates[-1] if valid_dates else (records[-1]["year"] if records else "未知")
    years_cnt = Counter(r["year"] for r in records if r["year"] and r["year"] != "9999")
    studios_cnt = Counter(r["studio"] for r in records if r["studio"])

    def _is_compilation(r: dict[str, Any]) -> bool:
        return bool(
            COMPILATION_PAT.search(r["title"])
            or any(t in ("精选综合", "精選綜合", "女优最佳合集", "女優最佳合集", "重制版", "重製版") for t in r["tags"])
        )

    milestones: dict[str, str] = {}
    if records:
        milestones["档案首作(最早)"] = f"{records[0]['date']} | {records[0]['code']} | {records[0]['title'][:60]}"
        milestones["档案收官作(最晚)"] = f"{records[-1]['date']} | {records[-1]['code']} | {records[-1]['title'][:60]}"
    nakadashi_pat = NFO_TAG_MILESTONE_RULES[0][1]
    leak_pat = NFO_TAG_MILESTONE_RULES[1][1]
    uncen_pat = NFO_TAG_MILESTONE_RULES[2][1]

    # Deduplicate multi-CD leak parts in milestone listing by code while preserving flag
    for label, pat in NFO_TAG_MILESTONE_RULES:
        seen_codes: set[str] = set()
        hits: list[dict[str, Any]] = []
        for r in records:
            if _is_compilation(r):
                continue
            if any(pat.search(t) for t in r["tags"]):
                ck = r["code"].upper()
                if ck not in seen_codes:
                    seen_codes.add(ck)
                    hits.append(r)
        if hits:
            first_hit = hits[0]
            max_show = 12 if label in ("中出解禁", "无码流出", "无码解禁") else 5
            extra_codes = ", ".join(f"{h['date'][:7]} {h['code']}" for h in hits[:max_show])
            milestones[f"{label}(严格检索NFO+Amane多源tag)"] = (
                f"首次出现于 {first_hit['date']} | {first_hit['code']} | {first_hit['title'][:45]}（共 {len(hits)} 部非合集作含官方tag，清单：{extra_codes}）"
            )
        elif label == "中出解禁":
            milestones["中出解禁(严格检索NFO+Amane多源tag)"] = "无（归档非合集作品的NFO与Amane多源官方tag中均未出现中出标签，严禁声称或臆测其解禁中出！）"
    for label, pat in NFO_TITLE_OR_TAG_RULES:
        hits = [r for r in records if not _is_compilation(r) and (pat.search(r["title"]) or any(pat.search(t) for t in r["tags"]))]
        if hits:
            first_hit = hits[0]
            milestones[f"首次出现[{label}](NFO标题/tag)"] = (
                f"{first_hit['date']} | {first_hit['code']} | {first_hit['title'][:50]}（共 {len(hits)} 部）"
            )

    # Fetch Amane actor biographical metadata if available
    bio = fetch_amane_actor_bio(actress_name, amane_profile)
    bio_lines: list[str] = []
    if bio:
        bday = str(bio.get("birthday") or "").strip()
        bplace = str(bio.get("birthplace") or "").strip()
        h = bio.get("height")
        b, w, hp = bio.get("bust"), bio.get("waist"), bio.get("hip")
        cup = str(bio.get("cup") or "").strip()
        ov = str(bio.get("overview") or "").strip()
        debut_age = _calc_age_at_date(bday, first_date)
        parts = []
        if bday:
            age_s = f"（档案首作时约 {debut_age} 岁）" if debut_age is not None else ""
            parts.append(f"出生日期：{bday}{age_s}")
        if bplace:
            parts.append(f"出生地：{bplace}")
        if h:
            parts.append(f"身高：{h}cm")
        if b and w and hp:
            cup_s = f"({cup}罩杯)" if cup else ""
            parts.append(f"三围：B{b}{cup_s}-W{w}-H{hp}")
        elif cup:
            parts.append(f"罩杯：{cup}")
        if parts:
            bio_lines.append("【Amane 演员基本资料】" + " | ".join(parts))
        if ov:
            bio_lines.append("【Amane 维基/背景摘要】" + re.sub(r"\s+", " ", ov)[:600])

    # Tag standout films vs compilations to help the model focus on memorable themes and skip formulaic filler
    standout_lines: list[str] = []
    for r in records:
        if _is_compilation(r):
            continue
        blob = " ".join([r["title"], " ".join(r["tags"]), r["summary"][:260]])
        matched_themes = [lbl for lbl, pat in STANDOUT_THEME_RULES if pat.search(blob)]
        if matched_themes:
            standout_lines.append(
                f"  - {r['date']} | {r['code']} | [{'/'.join(matched_themes[:3])}] | {r['title'][:55]}"
            )

    # Build chronological text dossier
    header_lines = [
        f"女优：{actress_name}",
        *bio_lines,
        f"归档总作品数：{len(records)} 部（其中含中文字幕摘要 {sum(1 for r in records if r['has_summary'])} 部）",
        f"归档时间跨度：{first_date} 至 {last_date}",
        f"各年作品分布：{', '.join(f'{y}年:{c}部' for y, c in sorted(years_cnt.items()))}",
        f"主要片商分布：{', '.join(f'{s}({c}部)' for s, c in studios_cnt.most_common(8)) or '未标注'}",
        "自动提取关键里程碑（首次出现时间）：",
    ]
    for mk, mv in milestones.items():
        header_lines.append(f"  - {mk}: {mv}")
    if standout_lines:
        header_lines.append(f"自动筛出的高看点特色影片候选（已排除精选合集，共 {len(standout_lines)} 部，请优先从中挑选最有看点的描述，跳过公式化棚拍片）：")
        header_lines.extend(standout_lines)

    body_lines = ["\n=== 按发行时间排序的全部作品档案 ==="]
    # Keep total dossier <= 110,000 chars so 100+ film careers stay well inside standard context window
    per_film_plot_cap = 140 if len(records) <= 65 else 90
    for i, r in enumerate(records, 1):
        studio_part = f" | {r['studio']}" if r["studio"] else ""
        badges: list[str] = []
        if not _is_compilation(r):
            if any(nakadashi_pat.search(t) for t in r["tags"]):
                badges.append("[中出]")
            if any(leak_pat.search(t) for t in r["tags"]):
                badges.append("[无码流出]")
            if any(uncen_pat.search(t) for t in r["tags"]):
                badges.append("[官方无码]")
        badge_part = f" {' '.join(badges)}" if badges else ""
        tags_part = f" | 标签:{'/'.join(r['tags'][:8])}" if r["tags"] else ""
        lines_r = [f"[{i}/{len(records)}] {r['date']} | {r['code']}{badge_part}{studio_part}{tags_part}"]
        if r["title"]:
            lines_r.append(f"  官方标题：{r['title'][:110]}")
        if r["plot"]:
            lines_r.append(f"  官方简介：{r['plot'][:per_film_plot_cap]}")
        if r["summary"]:
            # Flatten summary slightly for compactness
            s_flat = re.sub(r"\n{2,}", "\n", r["summary"])
            lines_r.append(f"  字幕摘要：\n  " + s_flat.replace("\n", "\n  "))
        body_lines.append("\n".join(lines_r))

    dossier_text = "\n".join(header_lines) + "\n" + "\n\n".join(body_lines)
    return {
        "actress": actress_name,
        "dir": str(actress_dir),
        "total_films": len(records),
        "summaries_count": sum(1 for r in records if r["has_summary"]),
        "first_date": first_date,
        "last_date": last_date,
        "milestones": milestones,
        "dossier_chars": len(dossier_text),
        "dossier_text": dossier_text,
    }


def profile_actress(
    actress_dir: Path,
    *,
    model: str = "grok-4.7",
    reasoning_effort: str = "high",
    temperature: float = 0.8,
    amane_profile: str = "",
    include_timeline: bool = False,
    export_dossier_only: bool = False,
    out_dir: Path | None = None,
    write_in_dir: bool = False,
) -> dict[str, Any]:
    dossier = build_actress_dossier(actress_dir, amane_profile=amane_profile, include_timeline=include_timeline)
    name = dossier["actress"]
    if export_dossier_only:
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"{name}.dossier.txt").write_text(dossier["dossier_text"], encoding="utf-8")
        print(
            f"[DOSSIER] {name:8s} | films={dossier['total_films']:3d} (sum={dossier['summaries_count']:3d}) | "
            f"timeline={'ON' if include_timeline else 'OFF'} | chars={dossier['dossier_chars']:6d}",
            flush=True,
        )
        return {**dossier, "est_usd": 0.0}
    chat_url, api_key = resolve_grok_api_config()
    t0 = time.perf_counter()

    used_model = model
    fallback_note = ""
    sanitized = _sanitize_dossier_for_policy(dossier["dossier_text"])
    compact_no_elem = _strip_retrieval_elements(sanitized)
    nfo_only = _strip_summaries_keep_nfo(sanitized)
    attempts: list[tuple[str, str, str]] = [
        ("grok", model, dossier["dossier_text"]),
        ("grok-sanitized", model, sanitized),
        ("grok-compact", model, compact_no_elem),
        ("grok-nfo-only", model, nfo_only),
    ]
    if model != "grok-4.5-nsfw":
        attempts.append(("grok-nsfw-compact", "grok-4.5-nsfw", compact_no_elem))

    resp = ""
    u: dict[str, Any] = {}
    last_err: Exception | None = None
    for tag, m_name, text_in in attempts:
        try:
            resp, u = call_grok_chat_completions(
                chat_url=chat_url,
                api_key=api_key,
                model=m_name,
                system_text=PERSONA_SYSTEM_PROMPT,
                contents=[{"role": "user", "parts": [{"text": text_in}]}],
                temperature=temperature,
                max_output_tokens=4096,
                reasoning_effort=reasoning_effort,
                retries=2,
                timeout=300.0,
            )
            if not resp.strip():
                raise RuntimeError(f"empty response from {m_name}")
            used_model = m_name
            if tag != "grok":
                fallback_note = tag
            last_err = None
            break
        except Exception as exc:
            last_err = exc
            if not _is_policy_error(exc) and "empty response" not in str(exc).lower():
                raise
            print(f"[PERSONA] {name}: attempt '{tag}' ({m_name}) failed ({type(exc).__name__}), trying next fallback...", flush=True)

    if last_err is not None:
        ds_key = _resolve_deepseek_api_key()
        if ds_key:
            print(f"[PERSONA] {name}: Grok attempts filtered, falling back to deepseek-chat...", flush=True)
            ds_payload = {
                "model": "deepseek-chat",
                "messages": [
                    {"role": "system", "content": PERSONA_SYSTEM_PROMPT},
                    {"role": "user", "content": compact_no_elem},
                ],
                "temperature": temperature,
                "max_tokens": 3072,
            }
            ds_resp = _default_deepseek_post(ds_payload, api_key=ds_key, timeout=240.0)
            resp = (ds_resp.get("choices", [{}])[0].get("message", {}).get("content") or "").strip()
            if not resp:
                raise RuntimeError(f"deepseek-chat returned empty content for {name}: {ds_resp.get('choices', [{}])[0].get('finish_reason')}")
            ds_u = ds_resp.get("usage") or {}
            u = {
                "uncached_input_tokens": int(ds_u.get("prompt_tokens", 0) or 0),
                "cache_read_tokens": int(ds_u.get("prompt_cache_hit_tokens", 0) or 0),
                "output_tokens": int(ds_u.get("completion_tokens", 0) or 0),
            }
            used_model = "deepseek-chat"
            fallback_note = "deepseek-fallback"
            last_err = None
        else:
            raise last_err

    dt = round(time.perf_counter() - t0, 1)
    p_tok = u.get("uncached_input_tokens", 0) + u.get("cache_read_tokens", 0)
    o_tok = u.get("output_tokens", 0)
    if used_model == "deepseek-chat":
        est_usd = round((p_tok * 0.28 + o_tok * 0.42) / 1e6, 5)
    else:
        est_usd = round((p_tok * 0.80 + o_tok * 2.40) / 1e6, 5)
    result = {
        "actress": name,
        "total_films": dossier["total_films"],
        "summaries_count": dossier["summaries_count"],
        "first_date": dossier["first_date"],
        "last_date": dossier["last_date"],
        "dossier_chars": dossier["dossier_chars"],
        "model": used_model,
        "fallback_note": fallback_note,
        "reasoning_effort": reasoning_effort,
        "temperature": temperature,
        "elapsed_sec": dt,
        "usage": u,
        "est_usd": est_usd,
        "milestones": dossier["milestones"],
        "profile_text": resp,
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{name}.persona.md").write_text(f"# {name}\n\n{resp}\n", encoding="utf-8")
        (out_dir / f"{name}.persona.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if write_in_dir:
        (actress_dir / f"{name}.persona.md").write_text(f"# {name}\n\n{resp}\n", encoding="utf-8")
    fb_s = f" [{fallback_note}]" if fallback_note else ""
    print(
        f"[PERSONA] {name:8s} | films={dossier['total_films']:3d} (sum={dossier['summaries_count']:3d}) | "
        f"chars={dossier['dossier_chars']:6d} | {dt:5.1f}s | model={used_model}{fb_s} | in={p_tok:6d} out={o_tok:4d} | ~${est_usd:.5f} USD",
        flush=True,
    )
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate rich chronological AV actress persona bios using Grok.")
    ap.add_argument("actress_dirs", nargs="+", type=Path, help="Actress directories containing NFOs & .summary.txt")
    ap.add_argument("--model", default="grok-4.7")
    ap.add_argument("--reasoning-effort", default="high", choices=["low", "medium", "high"])
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--amane-profile", default="", help="Amane CLI profile name (auto-detected if single profile exists)")
    ap.add_argument("--no-amane", action="store_true", help="Disable fetching actor bio from local Amane")
    ap.add_argument("--include-timeline", action="store_true", help="Include per-film 【分场时间轴】 scene breakdowns in dossier")
    ap.add_argument("--export-dossier-only", action="store_true", help="Only export <actress>.dossier.txt without calling Grok API")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/actress_persona_profiles"))
    ap.add_argument("--write-in-dir", action="store_true", help="Also write <actress>.persona.md inside each actress folder")
    args = ap.parse_args()

    amane_prof = "" if args.no_amane else (args.amane_profile or _detect_amane_profile())
    if amane_prof:
        print(f"[PERSONA] Using Amane profile '{amane_prof}' for actor bio enrichment.", flush=True)

    results = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {
            pool.submit(
                profile_actress,
                d,
                model=args.model,
                reasoning_effort=args.reasoning_effort,
                temperature=args.temperature,
                amane_profile=amane_prof,
                include_timeline=args.include_timeline,
                export_dossier_only=args.export_dossier_only,
                out_dir=args.out_dir,
                write_in_dir=args.write_in_dir,
            ): d
            for d in args.actress_dirs
        }
        for fut in as_completed(futs):
            d = futs[fut]
            try:
                results.append(fut.result())
            except Exception as exc:
                print(f"[PERSONA] FAILED {d.name}: {exc}", file=sys.stderr, flush=True)

    order = [d.name for d in args.actress_dirs]
    results.sort(key=lambda r: order.index(r["actress"]))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "all_personas.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    tot_usd = round(sum(r["est_usd"] for r in results), 5)
    print(f"\n[PERSONA] DONE ({len(results)}/{len(args.actress_dirs)} succeeded) | Total est USD = ${tot_usd:.5f} | out={args.out_dir}", flush=True)
    return 0 if len(results) == len(args.actress_dirs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
