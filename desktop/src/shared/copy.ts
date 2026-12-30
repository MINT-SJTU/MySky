/**
 * Clean-room voice stop-phrase matcher & Chinese UI copy normalizer for MySky.
 */

export const BARGE_IN_VOICE_HINT = "已暂停，请直接说要改什么…";
export const LIVE_ACT_VOICE_HINT = "边听边做中，可直接补充或说「停」";
export const BARGE_IN_DRAFT_HINT = "已暂停，改好后按回车发送";
export const STEER_SENT_TOAST = "已发送新指令";

const ZH_IMMEDIATE_STOP_UNITS = [
  "停止执行",
  "停止操作",
  "停止任务",
  "全部停止",
  "停下来",
  "停手",
  "停停停",
  "停停",
  "不要操作了",
  "不要操作",
  "别操作了",
  "别操作",
  "不要点了",
  "不要点",
  "别点了",
  "别点",
  "不要动",
  "别动",
];
const ZH_IMMEDIATE_STOP_SET = new Set(ZH_IMMEDIATE_STOP_UNITS);

const ZH_FINAL_STOP_UNITS = [
  ...ZH_IMMEDIATE_STOP_UNITS,
  // Common Chinese steering openers ("停一下，别往下滚了…"): barge-in already pauses
  // execution at speech onset, so wait for final transcript before aborting the session.
  "停一下",
  "停下",
  "停住",
  "停止运行",
  "停止",
  "停",
  "暂停执行",
  "暂停操作",
  "暂停任务",
  "暂停运行",
  "暂停一下",
  "暂停",
  "取消执行",
  "取消操作",
  "取消任务",
  "取消",
  "算了",
  "哦不对",
  "不对",
  "等等",
];

const EN_IMMEDIATE_STOP_SET = new Set(["stop now", "stop it", "abort", "halt", "please stop"]);
const EN_FINAL_STOP_SET = new Set([
  ...EN_IMMEDIATE_STOP_SET,
  "stop",
  "cancel",
  "cancel it",
  "cancel that",
  "pause",
]);
const EN_STANDALONE_FINAL_STOP_SET = new Set(["wait"]);
const EN_FINAL_STOP_TOKEN_UNITS: string[][] = [...EN_FINAL_STOP_SET]
  .map((phrase) => phrase.split(" "))
  .sort((a, b) => b.length - a.length);

const EN_STOP_POLITE_WORDS = new Set(["please", "now"]);

function decomposeEnStopClause(clause: string): string[] | null {
  const rawTokens = clause.split(/\s+/).filter(Boolean);
  if (rawTokens.length === 0) return null;
  const units: string[] = [];
  let idx = 0;
  let sawStop = false;
  while (idx < rawTokens.length) {
    let matched: string | null = null;
    let step = 0;
    for (const candidate of EN_FINAL_STOP_TOKEN_UNITS) {
      if (idx + candidate.length > rawTokens.length) continue;
      let ok = true;
      for (let k = 0; k < candidate.length; k += 1) {
        if (rawTokens[idx + k] !== candidate[k]) {
          ok = false;
          break;
        }
      }
      if (ok) {
        matched = candidate.join(" ");
        step = candidate.length;
        break;
      }
    }
    if (matched) {
      units.push(matched);
      sawStop = true;
      idx += step;
      continue;
    }
    if (EN_STOP_POLITE_WORDS.has(rawTokens[idx])) {
      units.push(rawTokens[idx]);
      idx += 1;
      continue;
    }
    return null;
  }
  return sawStop ? units : null;
}

const SINGLE_CHAR_DIRECTIONS = new Set(["上", "下", "左", "右"]);

function decomposeZhStopClause(clause: string): string[] | null {
  let rest = clause
    .replace(/^(?:请|先|快|赶紧|马上|立刻|帮我|给我)+/, "")
    .replace(/[吧呀啊啦呢咯哦]+$/, "");
  if (!rest) return null;
  const units: string[] = [];
  while (rest.length > 0) {
    rest = rest.replace(/^(?:请|先|快|赶紧|马上|立刻|帮我|给我)+/, "");
    const hit = ZH_FINAL_STOP_UNITS.find((u) => rest.startsWith(u));
    if (!hit) return null;
    units.push(hit);
    rest = rest.slice(hit.length).replace(/^[了吧呀啊啦呢咯哦]+/, "");
  }
  return units.length > 0 ? units : null;
}

/**
 * Detect standalone or punctuated multi-clause emergency stop phrases.
 *
 * When `partial` is true, only unambiguous interrupt cores match so normal
 * commands like "帮我取消点赞" or "暂停一下视频" never falsely abort mid-speech.
 */
export function isEmergencyStopUtterance(raw: string, opts?: { partial?: boolean }): boolean {
  const cleaned = (raw || "")
    .trim()
    .toLowerCase()
    .replace(/^[，,。.！!？?、；;\s]+|[，,。.！!？?、；;\s]+$/g, "");
  if (!cleaned) return false;
  const partial = Boolean(opts?.partial);

  const zhClauses = cleaned.split(/[，,。.！!？?、；;\s]+/).filter(Boolean);
  if (zhClauses.length > 0) {
    const collected: string[] = [];
    let allMatched = true;
    for (const clause of zhClauses) {
      if (PURE_VOICE_FILLERS.has(clause)) {
        continue;
      }
      const units = decomposeZhStopClause(clause);
      if (!units) {
        allMatched = false;
        break;
      }
      collected.push(...units);
    }
    if (allMatched && collected.length > 0) {
      return partial ? collected.some((u) => ZH_IMMEDIATE_STOP_SET.has(u)) : true;
    }
  }

  const enClauses = cleaned
    .split(/[，,。.！!？?、；;]+/)
    .map((c) => c.replace(/\s+/g, " ").trim())
    .filter(Boolean);
  if (!partial && enClauses.length === 1 && EN_STANDALONE_FINAL_STOP_SET.has(enClauses[0])) {
    return true;
  }
  if (enClauses.length > 0) {
    const collectedEn: string[] = [];
    let allEnMatched = true;
    let sawEnStopClause = false;
    for (const clause of enClauses) {
      const units = decomposeEnStopClause(clause);
      if (units) {
        collectedEn.push(...units);
        sawEnStopClause = true;
        continue;
      }
      const words = clause.split(/\s+/).filter(Boolean);
      if (words.length > 0 && words.every((w) => EN_STOP_POLITE_WORDS.has(w))) {
        collectedEn.push(...words);
        continue;
      }
      allEnMatched = false;
      break;
    }
    if (allEnMatched && sawEnStopClause && collectedEn.length > 0) {
      const hasImmediate =
        collectedEn.some((u) => EN_IMMEDIATE_STOP_SET.has(u)) ||
        collectedEn.filter((u) => u === "stop").length >= 2 ||
        (collectedEn.includes("stop") && collectedEn.some((u) => EN_STOP_POLITE_WORDS.has(u)));
      return partial ? hasImmediate : true;
    }
  }
  return false;
}

const PURE_VOICE_FILLERS = new Set([
  "啊",
  "嗯",
  "呃",
  "哦",
  "唉",
  "哎",
  "呀",
  "哇",
  "哈",
  "哼",
  "呵",
  "唔",
  "uh",
  "um",
  "ah",
  "eh",
  "oh",
  "hm",
  "hmm",
  "mm",
  "mhm",
  "erm",
  "er",
  "ん",
  "うん",
  "응",
  "음",
]);

const ZH_EMBEDDED_STOP_UNITS = ZH_FINAL_STOP_UNITS.filter(
  (u) =>
    u.length >= 2 &&
    u !== "取消" &&
    u !== "不对" &&
    u !== "哦不对" &&
    u !== "等等" &&
    u !== "别点" &&
    u !== "不要点",
);
const ZH_REMAINDER_STRIP_UNITS = ZH_FINAL_STOP_UNITS.filter(
  (u) => u.length >= 2 && u !== "别点" && u !== "不要点" && u !== "停止运行" && u !== "暂停运行",
);

const INNER_VOICE_PUNCT_RE = /[，,。.！!？?、；;：:\s"'“”‘’()（）[\]【】]+/g;
const HAS_CJK_RE = /[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]/;
const EN_TOKEN_SPLIT_RE = /[，,。.！!？?、；;：:\s"“”()（）[\]【】/\\_-]+/;

function splitEnTokens(cleaned: string): string[] {
  return cleaned
    .split(EN_TOKEN_SPLIT_RE)
    .map((t) => t.replace(/^['‘’]+|['‘’]+$/g, ""))
    .filter(Boolean);
}

function stripOuterVoicePunct(raw: string): string {
  return (raw || "")
    .trim()
    .toLowerCase()
    .replace(/^[，,。.！!？?、；;\s]+|[，,。.！!？?、；;\s]+$/g, "");
}

function hasEnBoundaryStopUnit(rawTokens: string[]): boolean {
  let start = 0;
  let end = rawTokens.length;
  while (start < end && EN_STOP_POLITE_WORDS.has(rawTokens[start])) start += 1;
  while (end > start && EN_STOP_POLITE_WORDS.has(rawTokens[end - 1])) end -= 1;
  const trimmed = rawTokens.slice(start, end);
  if (trimmed.length === 0) return false;
  for (const unit of EN_FINAL_STOP_TOKEN_UNITS) {
    if (unit.length > trimmed.length) continue;
    let prefixMatch = true;
    for (let i = 0; i < unit.length; i += 1) {
      if (trimmed[i] !== unit[i]) {
        prefixMatch = false;
        break;
      }
    }
    if (prefixMatch) return true;
    let suffixMatch = true;
    const off = trimmed.length - unit.length;
    for (let i = 0; i < unit.length; i += 1) {
      if (trimmed[off + i] !== unit[i]) {
        suffixMatch = false;
        break;
      }
    }
    if (suffixMatch) return true;
  }
  return false;
}

/**
 * Pure empty, punctuation-only, or spoken filler/cough utterances (`嗯/啊/uh/hmm/哈哈哈`)
 * safe to auto-resume after barge-in when no stop evidence is present.
 */
export function isPureVoiceFiller(raw: string): boolean {
  const cleaned = stripOuterVoicePunct(raw);
  if (!cleaned) return true;
  if (PURE_VOICE_FILLERS.has(cleaned)) return true;
  const dedup = cleaned.replace(/(.)\1+/g, "$1");
  if (PURE_VOICE_FILLERS.has(dedup)) return true;
  return !cleaned.replace(INNER_VOICE_PUNCT_RE, "");
}

/**
 * Strip emergency-stop cores and generic politeness/aspect particles so callers can measure
 * structural continuation length without maintaining any action-verb whitelist.
 */
function stripStopUnitsForLength(cleaned: string): string {
  if (!HAS_CJK_RE.test(cleaned)) {
    const tokens = splitEnTokens(cleaned);
    const kept: string[] = [];
    let idx = 0;
    while (idx < tokens.length) {
      let step = 0;
      for (const unit of EN_FINAL_STOP_TOKEN_UNITS) {
        if (idx + unit.length > tokens.length) continue;
        let ok = true;
        for (let k = 0; k < unit.length; k += 1) {
          if (tokens[idx + k] !== unit[k]) {
            ok = false;
            break;
          }
        }
        if (ok) {
          step = unit.length;
          break;
        }
      }
      if (step > 0) {
        idx += step;
        continue;
      }
      const w = tokens[idx];
      if (!PURE_VOICE_FILLERS.has(w) && !EN_STOP_POLITE_WORDS.has(w)) {
        kept.push(w);
      }
      idx += 1;
    }
    return kept.join(" ");
  }
  let rest = cleaned.replace(INNER_VOICE_PUNCT_RE, "");
  for (const unit of ZH_REMAINDER_STRIP_UNITS) {
    rest = rest.split(unit).join("");
  }
  rest = rest.replace(/停/g, "").replace(/一下/g, "");
  rest = rest
    .replace(/^(?:请|先|快|赶紧|马上|立刻|帮我|给我)+/, "")
    .replace(/[了吧呀啊啦呢咯哦]+/g, "");
  return rest.trim();
}

/**
 * Rule A (stop-evidence draft guard, zero verb whitelist):
 * When an utterance carries stop evidence (an earlier stop-phrase partial or a boundary/short
 * stop prefix/suffix like "停向下", "停一下停零下", "屏重停一下", "please stop clicking") yet is
 * not an exact stop command and does not contain a full natural-language continuation (>=6 CJK
 * chars or >=3 non-stop English words), hold it as an editable draft (and pause if active)
 * instead of auto-starting, auto-steering, or auto-resuming.
 */
export function isAmbiguousStopDraft(
  raw: string,
  opts?: { sawStopPreview?: boolean },
): boolean {
  const cleaned = stripOuterVoicePunct(raw);
  if (!cleaned || isPureVoiceFiller(cleaned) || isEmergencyStopUtterance(cleaned)) {
    return false;
  }
  const core = cleaned.replace(INNER_VOICE_PUNCT_RE, "");
  const trimmedPolite = core
    .replace(/^(?:请|先|快|赶紧|马上|立刻|帮我|给我)+/, "")
    .replace(/[了吧呀啊啦呢咯哦]+$/, "");
  const enTokens = !HAS_CJK_RE.test(cleaned) ? splitEnTokens(cleaned) : [];
  const hasEnBoundaryStop = enTokens.length > 0 && hasEnBoundaryStopUnit(enTokens);
  const hasStopEvidence =
    Boolean(opts?.sawStopPreview) ||
    hasEnBoundaryStop ||
    ZH_EMBEDDED_STOP_UNITS.some(
      (unit) => trimmedPolite.startsWith(unit) || trimmedPolite.endsWith(unit),
    ) ||
    trimmedPolite.endsWith("停") ||
    (trimmedPolite.startsWith("停") && trimmedPolite.length <= 3);
  if (!hasStopEvidence) return false;

  const rem = stripStopUnitsForLength(cleaned);
  if (!rem || isPureVoiceFiller(rem)) return true;
  if (!HAS_CJK_RE.test(rem)) {
    return rem.split(/\s+/).filter(Boolean).length < 3;
  }
  return rem.length < 6;
}

/**
 * Rule B (scene-based short-utterance guard during active runs, zero verb whitelist):
 * While a task is running, short non-stop voice interruptions (<=1 ASCII word, or <=4 CJK chars
 * after stripping generic politeness/aspect particles and whole-utterance repetition) are routed
 * into the editable draft box while keeping the task paused — never auto-resuming or blind-steering.
 * Idle utterances are NOT filtered by this rule so everyday short commands ("快进一下", "鼠标点一下",
 * "下一首", "截个图") dispatch normally when no task is running.
 */
export function isShortActiveVoiceDraft(raw: string): boolean {
  const cleaned = stripOuterVoicePunct(raw);
  if (!cleaned || isPureVoiceFiller(cleaned) || isEmergencyStopUtterance(cleaned)) {
    return false;
  }
  if (!HAS_CJK_RE.test(cleaned)) {
    const contentWords = splitEnTokens(cleaned)
      .filter((w) => !EN_STOP_POLITE_WORDS.has(w) && !PURE_VOICE_FILLERS.has(w))
      .map((w) => w.replace(/[‘’]/g, "'"));
    return new Set(contentWords).size <= 1;
  }
  const core = cleaned.replace(INNER_VOICE_PUNCT_RE, "");
  const stripped = core
    .replace(/^(?:请|先|快|赶紧|马上|立刻|帮我|给我)+/, "")
    .replace(/(?:一下|一点儿|一点|一会儿|一会)+/g, "")
    .replace(/[了吧呀啊啦呢咯哦]+$/g, "");
  const stem = stripped.replace(/^(.{2,6})\1+$/, "$1");
  return stem.length <= 4;
}

export function isIdleVoiceNoise(raw: string): boolean {
  const cleaned = stripOuterVoicePunct(raw);
  if (!cleaned) return true;
  if (SINGLE_CHAR_DIRECTIONS.has(cleaned)) return false;
  if (isPureVoiceFiller(cleaned)) return true;
  const core = cleaned.replace(INNER_VOICE_PUNCT_RE, "");
  if (core.length <= 1) return true;
  return /^(.)\1{2,}$/.test(cleaned);
}

/**
 * Translate technical protocol/safety phrases into concise Chinese UI copy.
 */
export function humanizeNoticeText(
  raw: string,
  opts?: { ok?: boolean; kind?: string },
): string {
  const text = (raw || "").trim();
  if (!text) return "";
  const speculativeMatch = text.match(/^边说边动\s*·\s*(.+)$/);
  if (speculativeMatch) {
    const inner = humanizeNoticeText(speculativeMatch[1], opts);
    return inner ? `边说边动 · ${inner}` : text;
  }
  const isErrorNotice = opts?.ok === false || opts?.kind === "error";
  if (/^noop$/i.test(text)) {
    return isErrorNotice
      ? "模型未返回可执行操作，任务未完成，请重试或换种说法。"
      : "当前无需操作";
  }
  if (/^(?:duplex_silent_no_progress|noop_without_progress)$/i.test(text)) {
    return "模型未返回可执行操作，任务未完成，请重试或换种说法。";
  }
  if (/^wait_without_progress$/i.test(text)) {
    return "画面持续无变化，已自动停止等待。";
  }
  if (/^(?:noop_settled|wait_settled|duplex_silent_gate)$/i.test(text)) {
    return isErrorNotice
      ? "模型未返回可执行操作，任务未完成，请重试或换种说法。"
      : "画面已稳定，操作完成";
  }
  if (/^(?:done|completed)$/i.test(text)) {
    return isErrorNotice ? "任务未完成，请调整指令或画面后重试。" : "已完成";
  }
  if (/^max_steps_reached$/i.test(text)) return "已达到最大执行步数，任务已停止。";
  if (/^human pointer takeover detected/i.test(text)) return "检测到你移动了鼠标，已自动暂停并交还控制权。";
  if (/\brepeated_scroll_no_progress\b/i.test(text)) {
    return "页面已滚动到底或顶部，画面无变化。";
  }
  if (/loop guard triggered:\s*repeated type_text\b/i.test(text)) {
    return "检测到连续重复输入相同内容，已自动停止。";
  }
  if (/loop guard triggered:\s*repeated scroll\b/i.test(text)) {
    return "画面未变化，已自动停止重复滚动。";
  }
  if (/loop guard triggered:\s*repeated annotate\b/i.test(text)) {
    return "画面未变化，已自动停止重复标注。";
  }
  if (/loop guard triggered:\s*repeated hotkey\b/i.test(text)) {
    return "画面未变化，已自动停止重复快捷键。";
  }
  if (/loop guard triggered|repeated identical clicks|repeated click/i.test(text)) {
    return "画面未变化，已自动停止重复点击。";
  }
  if (/^app_not_found\b/i.test(text)) {
    return "未找到对应桌面应用，请确认应用已安装或改用网页地址。";
  }
  const protectedMatch = text.match(/foreground window\s*'(.+?)'\s*is protected|protected foreground window\s*'(.+?)'/i);
  if (protectedMatch) {
    return `前台窗口「${protectedMatch[1] || protectedMatch[2] || "受保护应用"}」受保护，已暂停操作。`;
  }
  if (/^blocked:\s*protected foreground window\b/i.test(text)) {
    return "当前前台窗口受保护，已暂停操作。";
  }
  if (/^blocked:\s*protected target window\b/i.test(text)) {
    return "目标窗口受保护，已暂停操作。";
  }
  if (/^blocked:\s*unable to verify macOS drag target window\b/i.test(text)) {
    return "无法确认拖动目标窗口，已暂停操作。";
  }
  if (/^blocked:\s*macOS target window changed before input\b/i.test(text)) {
    return "目标窗口在操作前发生变化，已暂停操作。";
  }
  if (/^blocked:\s*unable to verify foreground window\b/i.test(text)) {
    return "无法确认当前前台窗口，请先切回目标应用后重试。";
  }
  if (/^blocked:\s*foreground window identity unavailable\b/i.test(text)) {
    return "无法获取前台窗口标识，已暂停本次操作。";
  }
  if (/^blocked:\s*foreground title changed\b/i.test(text)) {
    return "前台窗口标题发生变化，已重新确认界面。";
  }
  if (/^blocked:\s*foreground window changed\b/i.test(text)) {
    return "检测到前台窗口已切换，已暂停本次操作。";
  }
  if (/^blocked:\s*foreground window outside target display\b/i.test(text)) {
    return "当前前台窗口不在目标屏幕内，已暂停本次操作。";
  }
  const ptrMoveMatch = text.match(/^blocked:\s*pointer moved\s+(\d+)\s*px\b/i);
  if (ptrMoveMatch) {
    return `检测到鼠标移动（${ptrMoveMatch[1]}px），已自动暂停并交还控制权。`;
  }
  if (/^blocked:\s*stale pre-dispatch desktop sample\b/i.test(text)) {
    return "桌面状态采样超时，已暂停本次操作，请重试。";
  }
  if (/^blocked:\s*clipboard\b/i.test(text)) {
    return "剪贴板在粘贴前发生变化或状态不可确认，已取消本次粘贴以防误输。";
  }
  if (/^blocked:\s*macOS Quartz Unicode input unavailable\b/i.test(text)) {
    return "当前环境不支持 macOS 原生文字输入，已暂停本次操作。";
  }
  if (
    /^blocked:\s*(?:macOS|Windows) independent activation refused on secure text field\b/i.test(
      text,
    )
  ) {
    return "目标是密码输入框，已拒绝独立点击并暂停。";
  }
  if (
    /^blocked:\s*(?:macOS|Windows) independent activation unavailable\s*\(Accessibility permission not granted\)/i.test(
      text,
    )
  ) {
    return "缺少辅助功能权限，已暂停（未移动系统鼠标）。";
  }
  if (
    /^blocked:\s*(?:macOS|Windows) independent activation unavailable\s*\(Accessibility API unavailable\)/i.test(
      text,
    )
  ) {
    return "辅助功能接口不可用，已暂停（未移动系统鼠标）。";
  }
  if (
    /^blocked:\s*(?:macOS|Windows) independent activation unavailable\s*\(target control is disabled\)/i.test(
      text,
    )
  ) {
    return "目标控件当前不可用（已禁用），已暂停。";
  }
  if (
    /^blocked:\s*(?:macOS|Windows) independent activation unavailable\s*\((?:no accessibility element at target|no clickable accessibility control at target)\)/i.test(
      text,
    )
  ) {
    return "目标处无可独立点击的控件，已暂停（未移动系统鼠标）。";
  }
  if (
    /^blocked:\s*(?:macOS|Windows) independent activation unavailable\s*\((?:target outside verified foreground window|foreground window unreadable|foreground window identity unavailable)\)/i.test(
      text,
    )
  ) {
    return "目标不在当前前台窗口内，已暂停（未移动系统鼠标）。";
  }
  if (
    /^blocked:\s*macOS independent activation unavailable\s*\(AXPress failed/i.test(text)
  ) {
    return "目标控件不支持独立激活（AXPress 失败），已暂停。";
  }
  if (
    /^blocked:\s*Windows independent activation unavailable\s*\(UIA activation failed/i.test(text)
  ) {
    return "目标控件不支持独立激活（UIA 激活失败），已暂停。";
  }
  const indepActionMatch = text.match(
    /^blocked:\s*(?:macOS|Windows) independent activation unavailable\s*\((double_click|right_click|drag(?:_start|_move)?)\s+requires moving the (?:macOS|Windows) pointer\)/i,
  );
  if (indepActionMatch) {
    const kind = indepActionMatch[1].toLowerCase();
    const verb = kind === "double_click" ? "双击" : kind === "right_click" ? "右键" : "拖拽";
    return `${verb}暂不支持独立绿光标激活，已暂停（未移动系统鼠标）。`;
  }
  if (/^blocked:\s*(?:macOS|Windows) independent activation\b/i.test(text)) {
    return "当前目标无法独立激活，已暂停（未移动系统鼠标）。";
  }
  if (/^blocked:\s*(?:display bounds query failed|action preparation failed|macOS\b)/i.test(text)) {
    return "桌面执行前检查失败，请确认目标窗口和权限后重试。";
  }
  const riskyKeyMatch = text.match(/^risky hotkey\s+(.+)$/i);
  if (riskyKeyMatch) return `检测到高风险快捷键（${riskyKeyMatch[1].trim()}），需要确认后执行。`;
  if (/^model-flagged destructive\b/i.test(text)) {
    return "模型判定该操作存在破坏性风险，需要确认后执行。";
  }
  if (/^potentially destructive text\b/i.test(text)) return "检测到高风险命令输入，需要确认后执行。";
  if (/^user denied risky action:/i.test(text)) return "已拒绝执行高风险操作。";
  if (/^guide mode\b/i.test(text)) return "当前为仅标注指导模式，未执行物理操作。";
  if (/^gateway_error:/i.test(text)) {
    return `网关异常：${text.replace(/^gateway_error:\s*/i, "")}`;
  }

  const labeledAction = text.match(
    /^(double_click|right_click|click)\s*\((\d+,\s*\d+)\)\s*(?:—|-)\s*(.+)$/i,
  );
  if (labeledAction) {
    const kind = labeledAction[1].toLowerCase();
    const verb = kind === "double_click" ? "双击" : kind === "right_click" ? "右键点击" : "点击";
    return `${verb}「${labeledAction[3].trim()}」(${labeledAction[2]})`;
  }
  const labeledNoCoord = text.match(/^(double_click|right_click|click)\s*(?:—|-)\s*(.+)$/i);
  if (labeledNoCoord) {
    const kind = labeledNoCoord[1].toLowerCase();
    const verb = kind === "double_click" ? "双击" : kind === "right_click" ? "右键点击" : "点击";
    return `${verb}「${labeledNoCoord[2].trim()}」`;
  }
  const coordAction = text.match(/^(double_click|right_click|click)\s*\((\d+),\s*(\d+)\)$/i);
  if (coordAction) {
    const kind = coordAction[1].toLowerCase();
    const verb = kind === "double_click" ? "双击" : kind === "right_click" ? "右键点击" : "点击";
    return `${verb} (${coordAction[2]}, ${coordAction[3]})`;
  }
  const dragAction = text.match(/^drag\s*\((\d+,\s*\d+)\)\s*->\s*\((\d+,\s*\d+)\)$/i);
  if (dragAction) {
    return `拖动 (${dragAction[1]}) → (${dragAction[2]})`;
  }
  const structuredType = text.match(/^type_text\s*\((replace\s+)?(\d+)\s+chars\):\s*(.+)$/i);
  if (structuredType) {
    const prefix = structuredType[1] ? "替换输入" : "输入";
    return `${prefix}（${structuredType[2]} 字符）：${structuredType[3].trim()}`;
  }
  const typeAction = text.match(/^type_text\s+(.+)$/i);
  if (typeAction) return `输入「${typeAction[1].trim()}」`;
  const openAction = text.match(/^open_app\s+(.+)$/i);
  if (openAction) return `打开应用「${openAction[1].trim()}」`;
  const hotkeyAction = text.match(/^hotkey\s+(.+)$/i);
  if (hotkeyAction) return `按键 ${hotkeyAction[1].trim()}`;
  if (/^scroll\b/i.test(text)) return "滚动页面";
  if (/^wait\b/i.test(text)) return "等待界面稳定";
  return text;
}

/**
 * Translate backend gateway-probe error strings into concise Chinese UI messages.
 */
export function humanizeProbeError(raw: string): string {
  const text = (raw || "").trim();
  if (!text) return "连接失败，请检查服务状态。";
  if (/^gateway connection refused or unreachable$/i.test(text)) {
    return "无法连接到网关服务，请确认网关已启动且地址正确。";
  }
  if (/^gateway probe timed out$/i.test(text)) {
    return "网关探测超时，请检查服务状态或网络连接。";
  }
  if (/^invalid_health_payload$/i.test(text)) {
    return "网关健康检查响应格式无效，请确认地址指向 MySky 网关。";
  }
  if (/^failed to fetch$/i.test(text) || /networkerror/i.test(text)) {
    return "无法连接本地控制服务或网关，请检查服务是否已启动。";
  }
  if (/^unsupported gateway url scheme\b/i.test(text)) {
    return "网关地址协议不受支持，仅支持 ws://、wss://、http:// 或 https://。";
  }
  if (/^gateway url must include a hostname$/i.test(text)) {
    return "网关地址缺少主机名，请填写完整地址。";
  }
  if (/^gateway url (?:contains an invalid port|port out of range)$/i.test(text)) {
    return "网关地址端口号无效（范围 1–65535）。";
  }
  if (/^gateway url must be a non-empty url/i.test(text)) {
    return "网关地址不能为空，且不能包含空格或控制字符。";
  }
  if (/^gateway url is malformed$/i.test(text) || /^invalid ipv6 url$/i.test(text)) {
    return "网关地址格式无效，请检查协议、IPv6 方括号及端口写法。";
  }
  if (/^gateway url (?:query )?must not contain/i.test(text)) {
    return "网关地址中不允许包含账号密码或凭据参数，请在下方令牌栏单独填写。";
  }
  if (/^gateway_url is required when supplying gateway_auth_token$/i.test(text)) {
    return "填写鉴权令牌时必须同时提供网关地址。";
  }
  const httpErr = text.match(/^gateway HTTP error \(([^)]+)\)$/i);
  if (httpErr) {
    return `网关请求异常（${httpErr[1].trim()}），请检查服务配置。`;
  }
  const httpStatus = text.match(/^(?:gateway returned\s+)?HTTP\s+(\d+)$/i);
  if (httpStatus) {
    return `网关返回 HTTP ${httpStatus[1]}，请检查地址与鉴权配置。`;
  }
  const probeFailed = text.match(/^probe failed \(([^)]+)\)$/i);
  if (probeFailed) {
    return `连接探测失败（${probeFailed[1].trim()}），请检查网关地址。`;
  }
  return text;
}
