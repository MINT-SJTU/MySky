/**
 * Concise Chinese UI copy normalizer for MySky notices and gateway probe errors.
 * Voice stop/filler/draft classification lives strictly on the Python backend (`audio/pipeline.py`).
 */

export const BARGE_IN_VOICE_HINT = "已暂停，请直接说要改什么…";
export const LIVE_ACT_VOICE_HINT = "边听边做中，可直接补充或说「停」";
export const BARGE_IN_DRAFT_HINT = "已暂停，改好后按回车发送";
export const STEER_SENT_TOAST = "已发送新指令";

const NOTICE_STATIC_RULES: readonly [RegExp, string][] = [
  [/^(?:duplex_silent_no_progress|noop_without_progress)$/i, "模型未返回可执行操作，任务未完成，请重试或换种说法。"],
  [/^wait_without_progress$/i, "画面持续无变化，已自动停止等待。"],
  [/^max_steps_reached$/i, "已达到最大执行步数，任务已停止。"],
  [/^human pointer takeover detected/i, "检测到你移动了鼠标，已自动暂停并交还控制权。"],
  [/\brepeated_scroll_no_progress\b/i, "页面已滚动到底或顶部，画面无变化。"],
  [/loop guard triggered:\s*repeated type_text\b/i, "检测到连续重复输入相同内容，已自动停止。"],
  [/loop guard triggered:\s*repeated scroll\b/i, "画面未变化，已自动停止重复滚动。"],
  [/loop guard triggered:\s*repeated annotate\b/i, "画面未变化，已自动停止重复标注。"],
  [/loop guard triggered:\s*repeated hotkey\b/i, "画面未变化，已自动停止重复快捷键。"],
  [/loop guard triggered|repeated identical clicks|repeated click/i, "画面未变化，已自动停止重复点击。"],
  [/^app_not_found\b/i, "未找到对应桌面应用，请确认应用已安装或改用网页地址。"],
  [/^blocked:\s*protected foreground window\b/i, "当前前台窗口受保护，已暂停操作。"],
  [/^blocked:\s*protected target window\b/i, "目标窗口受保护，已暂停操作。"],
  [/^blocked:\s*unable to verify macOS drag target window\b/i, "无法确认拖动目标窗口，已暂停操作。"],
  [/^blocked:\s*macOS target window changed before input\b/i, "目标窗口在操作前发生变化，已暂停操作。"],
  [/^blocked:\s*unable to verify foreground window\b/i, "无法确认当前前台窗口，请先切回目标应用后重试。"],
  [/^blocked:\s*foreground window identity unavailable\b/i, "无法获取前台窗口标识，已暂停本次操作。"],
  [/^blocked:\s*foreground title changed\b/i, "前台窗口标题发生变化，已重新确认界面。"],
  [/^blocked:\s*foreground window changed\b/i, "检测到前台窗口已切换，已暂停本次操作。"],
  [/^blocked:\s*foreground window outside target display\b/i, "当前前台窗口不在目标屏幕内，已暂停本次操作。"],
  [/^blocked:\s*stale pre-dispatch desktop sample\b/i, "桌面状态采样超时，已暂停本次操作，请重试。"],
  [/^blocked:\s*clipboard\b/i, "剪贴板在粘贴前发生变化或状态不可确认，已取消本次粘贴以防误输。"],
  [/^blocked:\s*macOS Quartz Unicode input unavailable\b/i, "当前环境不支持 macOS 原生文字输入，已暂停本次操作。"],
  [
    /^blocked:\s*(?:macOS|Windows) independent activation refused on secure text field\b/i,
    "目标是密码输入框，已拒绝独立点击并暂停。",
  ],
  [
    /^blocked:\s*(?:macOS|Windows) independent activation unavailable\s*\(Accessibility permission not granted\)/i,
    "缺少辅助功能权限，已暂停（未移动系统鼠标）。",
  ],
  [
    /^blocked:\s*(?:macOS|Windows) independent activation unavailable\s*\(Accessibility API unavailable\)/i,
    "辅助功能接口不可用，已暂停（未移动系统鼠标）。",
  ],
  [
    /^blocked:\s*(?:macOS|Windows) independent activation unavailable\s*\(target control is disabled\)/i,
    "目标控件当前不可用（已禁用），已暂停。",
  ],
  [
    /^blocked:\s*(?:macOS|Windows) independent activation unavailable\s*\((?:no accessibility element at target|no clickable accessibility control at target)\)/i,
    "目标处无可独立点击的控件，已暂停（未移动系统鼠标）。",
  ],
  [
    /^blocked:\s*(?:macOS|Windows) independent activation unavailable\s*\((?:target outside verified foreground window|foreground window unreadable|foreground window identity unavailable)\)/i,
    "目标不在当前前台窗口内，已暂停（未移动系统鼠标）。",
  ],
  [
    /^blocked:\s*macOS independent activation unavailable\s*\(AXPress failed/i,
    "目标控件不支持独立激活（AXPress 失败），已暂停。",
  ],
  [
    /^blocked:\s*Windows independent activation unavailable\s*\(UIA activation failed/i,
    "目标控件不支持独立激活（UIA 激活失败），已暂停。",
  ],
  [/^blocked:\s*(?:display bounds query failed|action preparation failed|macOS\b)/i, "桌面执行前检查失败，请确认目标窗口和权限后重试。"],
  [/^model-flagged destructive\b/i, "模型判定该操作存在破坏性风险，需要确认后执行。"],
  [/^potentially destructive text\b/i, "检测到高风险命令输入，需要确认后执行。"],
  [/^user denied risky action:/i, "已拒绝执行高风险操作。"],
  [/^guide mode\b/i, "当前为仅标注指导模式，未执行物理操作。"],
  [/^scroll\b/i, "滚动页面"],
  [/^wait\b/i, "等待界面稳定"],
];

const PROBE_ERROR_STATIC_RULES: readonly [RegExp, string][] = [
  [/^gateway connection refused or unreachable$/i, "无法连接到网关服务，请确认网关已启动且地址正确。"],
  [/^gateway probe timed out$/i, "网关探测超时，请检查服务状态或网络连接。"],
  [/^invalid_health_payload$/i, "网关健康检查响应格式无效，请确认地址指向 MySky 网关。"],
  [/^failed to fetch$|networkerror/i, "无法连接本地控制服务或网关，请检查服务是否已启动。"],
  [/^unsupported gateway url scheme\b/i, "网关地址协议不受支持，仅支持 ws://、wss://、http:// 或 https://。"],
  [/^gateway url must include a hostname$/i, "网关地址缺少主机名，请填写完整地址。"],
  [/^gateway url (?:contains an invalid port|port out of range)$/i, "网关地址端口号无效（范围 1–65535）。"],
  [/^gateway url must be a non-empty url/i, "网关地址不能为空，且不能包含空格或控制字符。"],
  [/^gateway url is malformed$|^invalid ipv6 url$/i, "网关地址格式无效，请检查协议、IPv6 方括号及端口写法。"],
  [/^gateway url (?:query )?must not contain/i, "网关地址中不允许包含账号密码或凭据参数，请在下方令牌栏单独填写。"],
  [/^gateway_url is required when supplying gateway_auth_token$/i, "填写鉴权令牌时必须同时提供网关地址。"],
];

const CLICK_VERB = (kind: string): string =>
  kind === "double_click" ? "双击" : kind === "right_click" ? "右键点击" : "点击";

/**
 * Translate technical protocol/safety phrases into concise Chinese UI copy.
 */
export function humanizeNoticeText(raw: string, opts?: { ok?: boolean; kind?: string }): string {
  const text = (raw || "").trim();
  if (!text) return "";
  const spec = text.match(/^边说边动\s*·\s*(.+)$/);
  if (spec) {
    const inner = humanizeNoticeText(spec[1], opts);
    return inner ? `边说边动 · ${inner}` : text;
  }
  const isError = opts?.ok === false || opts?.kind === "error";
  if (/^noop$/i.test(text)) {
    return isError ? "模型未返回可执行操作，任务未完成，请重试或换种说法。" : "当前无需操作";
  }
  if (/^(?:noop_settled|wait_settled|duplex_silent_gate)$/i.test(text)) {
    return isError ? "模型未返回可执行操作，任务未完成，请重试或换种说法。" : "画面已稳定，操作完成";
  }
  if (/^(?:done|completed)$/i.test(text)) {
    return isError ? "任务未完成，请调整指令或画面后重试。" : "已完成";
  }

  let m: RegExpMatchArray | null;
  if ((m = text.match(/foreground window\s*'(.+?)'\s*is protected|protected foreground window\s*'(.+?)'/i))) {
    return `前台窗口「${m[1] || m[2] || "受保护应用"}」受保护，已暂停操作。`;
  }
  if ((m = text.match(/^blocked:\s*pointer moved\s+(\d+)\s*px\b/i))) {
    return `检测到鼠标移动（${m[1]}px），已自动暂停并交还控制权。`;
  }
  if (
    (m = text.match(
      /^blocked:\s*(?:macOS|Windows) independent activation unavailable\s*\((double_click|right_click|drag(?:_start|_move)?)\s+requires moving the (?:macOS|Windows) pointer\)/i,
    ))
  ) {
    const k = m[1].toLowerCase();
    const verb = k === "double_click" ? "双击" : k === "right_click" ? "右键" : "拖拽";
    return `${verb}暂不支持独立绿光标激活，已暂停（未移动系统鼠标）。`;
  }
  for (const [pattern, copy] of NOTICE_STATIC_RULES) {
    if (pattern.test(text)) return copy;
  }
  if (/^blocked:\s*(?:macOS|Windows) independent activation\b/i.test(text)) {
    return "当前目标无法独立激活，已暂停（未移动系统鼠标）。";
  }
  if ((m = text.match(/^risky hotkey\s+(.+)$/i))) {
    return `检测到高风险快捷键（${m[1].trim()}），需要确认后执行。`;
  }
  if (/^gateway_error:/i.test(text)) {
    return `网关异常：${text.replace(/^gateway_error:\s*/i, "")}`;
  }
  if ((m = text.match(/^(double_click|right_click|click)\s*\((\d+,\s*\d+)\)\s*(?:—|-)\s*(.+)$/i))) {
    return `${CLICK_VERB(m[1].toLowerCase())}「${m[3].trim()}」(${m[2]})`;
  }
  if ((m = text.match(/^(double_click|right_click|click)\s*(?:—|-)\s*(.+)$/i))) {
    return `${CLICK_VERB(m[1].toLowerCase())}「${m[2].trim()}」`;
  }
  if ((m = text.match(/^(double_click|right_click|click)\s*\((\d+),\s*(\d+)\)$/i))) {
    return `${CLICK_VERB(m[1].toLowerCase())} (${m[2]}, ${m[3]})`;
  }
  if ((m = text.match(/^drag\s*\((\d+,\s*\d+)\)\s*->\s*\((\d+,\s*\d+)\)$/i))) {
    return `拖动 (${m[1]}) → (${m[2]})`;
  }
  if ((m = text.match(/^type_text\s*\((replace\s+)?(\d+)\s+chars\):\s*(.+)$/i))) {
    return `${m[1] ? "替换输入" : "输入"}（${m[2]} 字符）：${m[3].trim()}`;
  }
  if ((m = text.match(/^type_text\s+(.+)$/i))) return `输入「${m[1].trim()}」`;
  if ((m = text.match(/^open_app\s+(.+)$/i))) return `打开应用「${m[1].trim()}」`;
  if ((m = text.match(/^hotkey\s+(.+)$/i))) return `按键 ${m[1].trim()}`;
  return text;
}

/**
 * Translate backend gateway-probe error strings into concise Chinese UI messages.
 */
export function humanizeProbeError(raw: string): string {
  const text = (raw || "").trim();
  if (!text) return "连接失败，请检查服务状态。";
  for (const [pattern, copy] of PROBE_ERROR_STATIC_RULES) {
    if (pattern.test(text)) return copy;
  }
  let m: RegExpMatchArray | null;
  if ((m = text.match(/^gateway HTTP error \(([^)]+)\)$/i))) {
    return `网关请求异常（${m[1].trim()}），请检查服务配置。`;
  }
  if ((m = text.match(/^(?:gateway returned\s+)?HTTP\s+(\d+)$/i))) {
    return `网关返回 HTTP ${m[1]}，请检查地址与鉴权配置。`;
  }
  if ((m = text.match(/^probe failed \(([^)]+)\)$/i))) {
    return `连接探测失败（${m[1].trim()}），请检查网关地址。`;
  }
  return text;
}
