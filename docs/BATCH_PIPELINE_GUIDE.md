# WhisperJAV 解耦批处理管线指南（跨平台 Dual-ASR + 独立翻译守护进程）

本文档说明如何在一台或多台机器（Linux + AMD ROCm / Windows + NVIDIA CUDA / CPU）上并行运行 **Dual-ASR 批处理** 与 **独立翻译批处理**，并通过本地缓存池 + 夜间静音窗 + 飞书心跳实现全自动无人值守运行。

---

## 1. 架构总览

整条管线已彻底解耦为两个独立进程，通过原目录的日文双 Schema 产物衔接：

```
NAS 影片目录 (.mp4 + .nfo)
   │
   ▼  [进程 1：whisperjav-asr-batch（GPU，可多机按目录并行）]
   │  1. 白天批量抽音至本地缓存池（23:00–09:00 夜间静音期零访问 NAS）
   │  2. Pass 1: anime-whisper（全片初稿）
   │  3. Stage 1B: kotoba-whisper-v2.0（仅补扫非喘息对话窗，跳过 ~60% 静音/喘息）
   │  4. 批量写回 NAS 原目录：`<stem>.ja.pass1.srt` + `<stem>.dual_asr.json`
   │  5. 飞书推送 `[WhisperJAV ASR]` 心跳（不报 token/费用）
   │
   ▼  [进程 2：whisperjav-translate-batch（直连 Gemini Neon v1beta API，单机常驻守护）]
      1. 白天（及睡前 15 分钟）一次性拉取 NAS 轻量产物（.dual_asr.json / .ja.pass1.srt / .nfo）
      2. 夜间静音期零读写 NAS，本地直连 Gemini v1beta API（默认 `https://www.mnapi.com`，模型 `gemini-4-neon`，开启 `BLOCK_NONE` 与自适应缓存）
      3. 分 Stage 解耦五级梯队：Stage 1 逐句翻译与 Stage 2 RAG 摘要各自独立走 `gemini_primary → gemini_neutral → gemini_chunked → deepseek → [STAGE-ERROR]`
      4. 触及 API 余额/配额不足时先写回白天已完成批次，保存 `.gemini_state.json` 断点并飞书告警，冷却后自动重试
      5. 白天每满 30 部（或某目录翻完 / 09:00 出静音期）批量写回 `.ja.pass1.chinese.srt` + `.gemini_meta.json` + `.summary.txt` 并幂等更新 `.nfo`
      6. 若发现 `.dual_asr.json` 且无 `.gemini_meta.json`（或历史 `.agy_meta.json`），自动升级覆盖旧 DeepSeek 字幕并保留 `.deepseek.bak`
      7. 飞书推送 `[WhisperJAV 翻译]` 心跳（拉取/写回/每30部/目录完成/静音/配额暂停与恢复）
```

---

## 2. 环境安装（任意平台）

在已安装 PyTorch（CUDA 或 ROCm）的 Python 环境中拉取仓库并可编辑安装（会自动注册 `whisperjav-asr-batch` 和 `whisperjav-translate-batch` 命令）：

```bash
git pull origin main
pip install -e . --no-deps --no-build-isolation

# 验证入口
whisperjav-asr-batch --help
whisperjav-translate-batch --help
```

### 跨平台硬件适配层（`whisperjav/batch/hardware.py`）

公共调度与 Dual-ASR 代码不包含任何平台/显卡厂商硬编码，全部通过 `--device-profile` 隔离在适配层：

| `--device-profile` | 适用平台 | 行为说明 |
|---|---|---|
| `auto`（默认） | 全部 | 自动探测：Linux `/dev/kfd` → `amd-rocm`；`nvidia-smi`/`CUDA_VISIBLE_DEVICES` → `cuda`；否则 `cpu` |
| `cuda` | Windows / Linux + NVIDIA | **零 AMD/ROCm 环境变量**；Stage 1B `kotoba` 使用原生 `sdpa` 注意力 |
| `amd-rocm` | Linux + AMD ROCm (780M 等) | 自动设置 `HSA_OVERRIDE_GFX_VERSION=11.0.0`、MIGraphX 缓存、`render` 组与 `AMD_SERIALIZE_KERNEL=3` 重试；Stage 1B 使用 `eager` 注意力 |
| `cpu` | 无独显环境 | 纯 CPU 回退 |

---

## 3. 启动 Dual-ASR 批处理（支持多机并行）

### 3.1 Linux + AMD ROCm（本机示例）

```bash
PYTHONUNBUFFERED=1 whisperjav-asr-batch \
  --device-profile auto \
  --dual-asr \
  --stream \
  --quiet-window 23:00-09:00 \
  --stage-hi-hours 300 \
  --stage-lo-hours 150 \
  --heartbeat-every-videos 10 \
  --duration-catalog ~/.cache/whisperjav_staging/duration_catalog.json \
  --on-event-hook "python scripts/notify_feishu_actress.py" \
  "/mnt/AdultArchive/AV/演员A" "/mnt/AdultArchive/AV/演员B"
```

### 3.2 Windows + NVIDIA CUDA（另一台机器并行示例）

```powershell
whisperjav-asr-batch `
  --device-profile cuda `
  --dual-asr `
  --stream `
  --quiet-window 23:00-09:00 `
  --stage-hi-hours 300 `
  --stage-lo-hours 150 `
  --heartbeat-every-videos 10 `
  --on-event-hook "python -m whisperjav.batch.feishu_hook" `
  "Z:\AV\葵つかさ" "Z:\AV\初川みなみ" "Z:\AV\つぼみ"
```

> **多机并行注意事项**：
> 1. **按女优目录分片、严禁多机分配同一目录**（避免重复抽音与并发写回同一路径）。当前全库待处理统计与本机已占用的 33 位目录清单已同步保存在 NAS 根目录 `AV/av_subtitle_targets.md`。
> 2. 每台机器本地缓存目录（默认 `~/.cache/whisperjav_staging`，Windows 为 `%USERPROFILE%\.cache\whisperjav_staging`）各自独立，互不干扰。
> 3. 进程支持随时中断重启，已完成影片通过本地 `manifest.json` 与 NAS 已写回文件自动跳过。

### 3.3 Dual-ASR 常用参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--device-profile` | `auto` | 硬件适配层：`auto` / `amd-rocm` / `cuda` / `cpu` |
| `--dual-asr` / `--no-dual-asr` | 开启 | Stage 1B `kotoba-whisper-v2.0` 对话窗交叉校验 |
| `--quiet-window` | 无 | 夜间静音窗（如 `23:00-09:00`），期间完全不读写 NAS |
| `--stage-hi-hours` / `--stage-lo-hours` | `300` / `150` | 本地音频缓存高/低水位（小时），触及低水位才唤醒 NAS 批量补拉 |
| `--heartbeat-every-videos` | `10` | 每新完成 N 部发一次飞书阶段心跳（`0` 关闭） |
| `--on-event-hook` | 无 | 接收 JSON 心跳的命令（`python -m whisperjav.batch.feishu_hook` 或 `python scripts/notify_feishu_actress.py`） |

---

## 4. 启动独立翻译批处理守护进程

翻译守护进程直接调用 Gemini v1beta API（零 GPU 占用，默认端点 `https://www.mnapi.com`，默认模型 `gemini-4-neon`）。API 凭据通过环境变量（`GEMINI_API_BASE` / `GEMINI_API_KEY`）或 `~/.config/WhisperJAV/gemini_site.env`（`GEMINI_SITE_API_BASE` / `GEMINI_SITE_API_KEY`）提供。

### 4.1 常驻守护模式（推荐，自动接力 ASR 产出）

支持通过 `--profile` 一键热切换档位（默认 `hybrid` 推荐主力档）：

```bash
# 默认推荐主力档（hybrid：flash-3.5-lite bs=120 初稿 + gemini-4-neon 稀疏 P4 精修与共享缓存摘要）
PYTHONUNBUFFERED=1 whisperjav-translate-batch \
  --profile hybrid \
  --workers 12 \
  --dual-asr-only \
  --quiet-window 23:00-09:00 \
  --writeback-batch-size 30 \
  --heartbeat-every-videos 30 \
  --on-event-hook "python -m whisperjav.batch.feishu_hook" \
  "/mnt/AdultArchive/AV"

# 热切换至纯旗舰档（neon：全流程纯 gemini-4-neon bs=60）或极速低价档（fast：全流程 flash-3.5-lite）
whisperjav-translate-batch --profile neon --workers 12 --dual-asr-only "/mnt/AdultArchive/AV"
whisperjav-translate-batch --profile fast --workers 20 --dual-asr-only "/mnt/AdultArchive/AV"
```

### 4.2 一次性单轮清库或单片测试

```bash
# 单轮拉取、翻译、写回后自动退出（默认 hybrid 档）
whisperjav-translate-batch --once --profile hybrid "/mnt/AdultArchive/AV/椎名心春"

# 单片/目录直翻（输出到临时目录，不覆盖 NAS 原字幕）
python -m whisperjav.batch.gemini_translate \
  "/mnt/AdultArchive/AV/椎名心春/2025/GVH-712/GVH-712.dual_asr.json" \
  --profile hybrid --write-summary \
  --out-dir /tmp/tx_preview --overwrite
```

### 4.3 翻译守护进程关键参数与机制

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--profile` | `hybrid` | 档位热切换：`hybrid`（`flash-3.5-lite` `bs=120` 初稿 + `gemini-4-neon` 单轮稀疏 P4 总编与 70%+ 缓存摘要）；`neon`（纯 `gemini-4-neon` `bs=60`）；`fast`（纯 `flash-3.5-lite` `bs=120`） |
| `--api-base` / `--api-key` | 环境或 `~/.config/WhisperJAV/gemini_site.env` | 自动规范化为 `.../v1beta/models/<model>:generateContent` 并设置 `safetySettings: BLOCK_NONE` |
| `--model` / `--editor-model` / `--summary-model` | 随 `--profile` | 可按需单独覆盖 Stage 1 / Stage 1.5 / Stage 2 模型；配合 `--polish/--no-polish` 与 `--batch-size` 灵活微调 |
| `--thinking-budget` | `0` | Gemini `thinkingBudget`（`-1` 为不传 `thinkingConfig`）；自动探测前缀缓存并自适应滑动窗口 |
| `--workers` | `12` | 并行 API 翻译并发数（默认 `12`，可按端点吞吐调整 `10–20`） |
| `--dual-asr-only` / `--no-dual-asr-only` | 关闭 | 仅拉取并翻译存在 `.dual_asr.json` 的影片（全库跑 `AV/` 根目录时必开，避免误翻旧版单 ASR） |
| `--upgrade-deepseek` / `--no-upgrade-deepseek` | 开启 | 存在 `.dual_asr.json` 且无 `.gemini_meta.json`（及历史 `.agy_meta.json`）时，自动重翻覆盖旧 DeepSeek 字幕并保留 `.deepseek.bak` |
| `--write-summary` / `--no-write-summary` | 开启 | 独立 Stage 2 生成面向 RAG 的纯文本 `<片名>.summary.txt`（剧情总览 + 检索要素 + 精准分场时间轴），自带五级梯队 |
| `--update-nfo` / `--no-update-nfo` | 开启 | 白天写回 NAS 时同步幂等追加到 `<片名>.nfo` 的 `<plot>` 末尾（保留原简介，夜间静音窗内零触碰 NAS） |
| `--deepseek-fallback` / `--no-deepseek-fallback` | 开启 | Tier 4 DeepSeek API 兜底（仅对 Gemini 被拦截的分片/摘要生效，不锁死下游 Stage） |
| `--quiet-window` | `23:00-09:00` | 睡前 15 分钟一次性拉完待翻轻量文件，夜间 0 读写 NAS 本地续翻，09:00 自动批量写回（传 `""` 关闭） |
| `--writeback-batch-size` | `30` | 白天每攒满 N 部（或某女优整目录翻完）批量写回 NAS 一次 |
| `--heartbeat-every-videos` | `30` | 每翻完 N 部推送一次 `[WhisperJAV 翻译]` 飞书阶段进度 |
| `--quota-recheck-sec` | `1800` | API 余额/配额耗尽（`insufficient_user_quota` / HTTP 402）时先写回白天已完成批次，推送告警，休眠指定秒数后重试 |
| `--nas-poll-interval` | `1800` | 白天空闲时每隔 N 秒扫描一次 NAS 新写回的 ASR 产物 |

---

## 5. 飞书通知配置

飞书通知复用 `whisperjav/batch/feishu_hook.py`，跨平台直接传 `--on-event-hook "python -m whisperjav.batch.feishu_hook"` 即可。

凭据通过环境变量或 `~/.config/slopemax/s3-daily.env`（可用 `FEISHU_ENV_FILE` 指定路径）提供：

```bash
FEISHU_APP_ID=...
FEISHU_APP_SECRET=...
FEISHU_RECEIVE_ID=...        # oc_... (群聊) / ou_... (个人 open_id)
FEISHU_RECEIVE_ID_TYPE=...   # 可省略，自动按前缀推断
```

推送事件一览：
- **ASR 进程（`[WhisperJAV ASR]`，无 token/费用）**：拉取开始/完成、进入夜间静音、每 N 部阶段进度、女优双 ASR 日文回写完成。
- **翻译进程（`[WhisperJAV 翻译]`，含名义刊例价参考与缓存命中率）**：NAS 批次读取完成、每 30 部阶段进度、批次写回 NAS 完成、女优中文字幕写回完成、夜间静音暂停/恢复、API 余额/配额暂停与自动恢复。
