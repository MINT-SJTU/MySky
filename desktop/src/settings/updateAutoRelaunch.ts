import type { UpdateStatusSnapshot } from "../shared/types.ts";

export const DEFAULT_AUTO_RELAUNCH_DELAY_MS = 500;
export type UpdateActionTrigger = "user_apply" | "manual_check" | "status_refresh";
export type AutoRelaunchFeedback = { ok: boolean; text: string };
export type RelaunchBlockerReason =
  | "browser_mode"
  | "dirty_settings"
  | "voice_download_active"
  | "voice_download_unknown"
  | "settings_busy";
export type AutoRelaunchOutcome =
  | "relaunched"
  | "cancelled"
  | `fallback_${RelaunchBlockerReason}`
  | "fallback_declined"
  | "fallback_error";
export type PostUpdateRelaunchDecision =
  | { action: "auto_relaunch"; feedback: AutoRelaunchFeedback }
  | { action: "manual_fallback"; reason: RelaunchBlockerReason; feedback: AutoRelaunchFeedback }
  | { action: "none"; reason: "not_user_apply" | "not_restart_required" | "stale_or_unmounted" };

export interface RelaunchPreconditionState {
  hasRelaunchBridge: boolean;
  dirtyCount: number;
  voiceDownloadActive?: boolean;
  voiceDownloadStatusKnown?: boolean;
  settingsBusy?: boolean;
}
export interface PostUpdateRelaunchInput extends RelaunchPreconditionState {
  trigger: UpdateActionTrigger;
  snapshot: Pick<UpdateStatusSnapshot, "state" | "restart_required"> | null | undefined;
  active: boolean;
}
export type RelaunchMode = "auto" | "manual";
export type RelaunchAppFn = (opts?: { mode?: RelaunchMode }) => Promise<boolean>;
export interface AutoRelaunchGuards {
  delayMs?: number;
  isActive: () => boolean;
  getDirtyCount: () => number;
  isVoiceDownloadActive?: () => boolean;
  isVoiceDownloadStatusKnown?: () => boolean;
  isSettingsBusy?: () => boolean;
  getRelaunchApp: () => RelaunchAppFn | undefined;
  setTimer?: (fn: () => void, ms: number) => unknown;
  clearTimer?: (handle: unknown) => void;
}
export interface ScheduleAutoRelaunchOptions extends AutoRelaunchGuards {
  onFallback: (feedback: AutoRelaunchFeedback, outcome: AutoRelaunchOutcome) => void;
}
export interface CompleteApplyUpdateOptions extends AutoRelaunchGuards {
  trigger: UpdateActionTrigger;
  snapshot: Pick<UpdateStatusSnapshot, "state" | "restart_required" | "message"> | null | undefined;
  setBusyRelaunching: () => void;
  clearBusyRelaunching: () => void;
  setFeedback: (feedback: AutoRelaunchFeedback) => void;
}
export interface AutoRelaunchHandle {
  cancel: () => void;
  done: Promise<AutoRelaunchOutcome>;
}

const START_FEEDBACK: AutoRelaunchFeedback = { ok: true, text: "更新已完成，正在自动重启生效…" };
const DECLINED_FEEDBACK: AutoRelaunchFeedback = {
  ok: false,
  text: "更新已完成，但自动重启未执行（当前可能有任务或语音模型正在下载，或暂无法确认后台状态），请稍后确认空闲再手动点击「立即重启生效」。",
};
const ERROR_FEEDBACK: AutoRelaunchFeedback = { ok: false, text: "更新已完成，但自动重启失败，请手动点击「立即重启生效」或手动重启 MySky。" };
const BLOCKER_FEEDBACK: Record<RelaunchBlockerReason, AutoRelaunchFeedback> = {
  browser_mode: { ok: true, text: "更新已完成，当前运行在浏览器模式无法自动重启，请手动重启 MySky 应用以生效。" },
  dirty_settings: { ok: false, text: "更新已完成，但当前有未保存的设置更改，未自动重启；请先保存或还原后再点击「立即重启生效」。" },
  voice_download_active: { ok: false, text: "更新已完成，但语音模型正在下载或变更中，未自动重启；请等待完成或取消后再点击「立即重启生效」。" },
  voice_download_unknown: { ok: false, text: "更新已完成，暂无法确认语音模型下载状态，未自动重启；请确认无下载任务后再点击「立即重启生效」。" },
  settings_busy: { ok: false, text: "更新已完成，请等待当前设置操作完成后再点击「立即重启生效」。" },
};

export function isUpdateRestartRequired(
  snapshot: Pick<UpdateStatusSnapshot, "state" | "restart_required"> | null | undefined,
): boolean {
  return Boolean(
    snapshot && snapshot.state !== "error" && (snapshot.restart_required || snapshot.state === "restart_required"),
  );
}

export function findAutoRelaunchBlocker(
  state: RelaunchPreconditionState,
): { reason: RelaunchBlockerReason; feedback: AutoRelaunchFeedback } | null {
  const reason: RelaunchBlockerReason | null = !state.hasRelaunchBridge
    ? "browser_mode"
    : state.dirtyCount > 0
      ? "dirty_settings"
      : state.voiceDownloadActive
        ? "voice_download_active"
        : state.voiceDownloadStatusKnown === false
          ? "voice_download_unknown"
          : state.settingsBusy
            ? "settings_busy"
            : null;
  return reason ? { reason, feedback: BLOCKER_FEEDBACK[reason] } : null;
}

function readGuardsState(opts: AutoRelaunchGuards) {
  const relaunchApp = opts.getRelaunchApp();
  return {
    relaunchApp,
    state: {
      hasRelaunchBridge: typeof relaunchApp === "function",
      dirtyCount: opts.getDirtyCount(),
      voiceDownloadActive: Boolean(opts.isVoiceDownloadActive?.()),
      voiceDownloadStatusKnown: opts.isVoiceDownloadStatusKnown?.() ?? true,
      settingsBusy: Boolean(opts.isSettingsBusy?.()),
    } satisfies RelaunchPreconditionState,
  };
}

export function decidePostUpdateRelaunch(input: PostUpdateRelaunchInput): PostUpdateRelaunchDecision {
  if (input.trigger !== "user_apply") return { action: "none", reason: "not_user_apply" };
  if (!input.active) return { action: "none", reason: "stale_or_unmounted" };
  if (!isUpdateRestartRequired(input.snapshot)) return { action: "none", reason: "not_restart_required" };
  const blocker = findAutoRelaunchBlocker(input);
  return blocker
    ? { action: "manual_fallback", ...blocker }
    : { action: "auto_relaunch", feedback: START_FEEDBACK };
}

export function schedulePostUpdateAutoRelaunch(opts: ScheduleAutoRelaunchOptions): AutoRelaunchHandle {
  const delayMs =
    typeof opts.delayMs === "number" && Number.isFinite(opts.delayMs) && opts.delayMs >= 0
      ? opts.delayMs
      : DEFAULT_AUTO_RELAUNCH_DELAY_MS;
  const setTimer = opts.setTimer ?? ((fn, ms) => globalThis.setTimeout(fn, ms));
  const clearTimer = opts.clearTimer ?? ((h) => globalThis.clearTimeout(h as ReturnType<typeof setTimeout>));

  let cancelled = false;
  let timerHandle: unknown = null;
  let resolveDone!: (outcome: AutoRelaunchOutcome) => void;
  const done = new Promise<AutoRelaunchOutcome>((resolve) => {
    resolveDone = resolve;
  });
  const canProceed = () => !cancelled && opts.isActive();
  const fail = (feedback: AutoRelaunchFeedback, outcome: AutoRelaunchOutcome) => {
    opts.onFallback(feedback, outcome);
    resolveDone(outcome);
  };
  const cancel = () => {
    if (cancelled) return;
    cancelled = true;
    if (timerHandle !== null) {
      clearTimer(timerHandle);
      timerHandle = null;
    }
    resolveDone("cancelled");
  };

  if (!canProceed()) {
    resolveDone("cancelled");
    return { cancel, done };
  }

  timerHandle = setTimer(() => {
    timerHandle = null;
    void (async () => {
      if (!canProceed()) return resolveDone("cancelled");
      const { relaunchApp, state } = readGuardsState(opts);
      const blocker = findAutoRelaunchBlocker(state);
      if (blocker) return fail(blocker.feedback, `fallback_${blocker.reason}`);
      try {
        const ok = await relaunchApp!({ mode: "auto" });
        if (!canProceed()) return resolveDone("cancelled");
        if (!ok) return fail(DECLINED_FEEDBACK, "fallback_declined");
        resolveDone("relaunched");
      } catch {
        if (!canProceed()) return resolveDone("cancelled");
        fail(ERROR_FEEDBACK, "fallback_error");
      }
    })();
  }, delayMs);

  return { cancel, done };
}

export function completeApplyUpdateWithAutoRelaunch(
  opts: CompleteApplyUpdateOptions,
): AutoRelaunchHandle | null {
  const active = opts.isActive();
  const decision = decidePostUpdateRelaunch({
    trigger: opts.trigger,
    snapshot: opts.snapshot,
    active,
    ...readGuardsState(opts).state,
  });
  if (decision.action === "auto_relaunch") {
    opts.setBusyRelaunching();
    opts.setFeedback(decision.feedback);
    return schedulePostUpdateAutoRelaunch({
      ...opts,
      onFallback: (feedback) => {
        if (!opts.isActive()) return;
        opts.clearBusyRelaunching();
        opts.setFeedback(feedback);
      },
    });
  }
  if (decision.action === "manual_fallback") {
    opts.setFeedback(decision.feedback);
  } else if (opts.trigger === "user_apply" && active && !isUpdateRestartRequired(opts.snapshot)) {
    opts.setFeedback({ ok: true, text: opts.snapshot?.message || "已同步最新版本。" });
  }
  return null;
}
