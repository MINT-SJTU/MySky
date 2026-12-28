import type { UpdateStatusSnapshot } from "../shared/types.ts";

export const DEFAULT_AUTO_RELAUNCH_DELAY_MS = 500;

export type UpdateActionTrigger = "user_apply" | "manual_check" | "status_refresh";

export interface AutoRelaunchFeedback {
  ok: boolean;
  text: string;
}

export type PostUpdateRelaunchDecision =
  | {
      action: "auto_relaunch";
      feedback: AutoRelaunchFeedback;
    }
  | {
      action: "manual_fallback";
      reason: "browser_mode" | "dirty_settings" | "settings_busy";
      feedback: AutoRelaunchFeedback;
    }
  | {
      action: "none";
      reason: "not_user_apply" | "not_restart_required" | "stale_or_unmounted";
    };

export interface PostUpdateRelaunchInput {
  trigger: UpdateActionTrigger;
  snapshot: Pick<UpdateStatusSnapshot, "state" | "restart_required"> | null | undefined;
  hasRelaunchBridge: boolean;
  dirtyCount: number;
  settingsBusy?: boolean;
  mounted: boolean;
  generationMatches: boolean;
}

export function isUpdateRestartRequired(
  snapshot: Pick<UpdateStatusSnapshot, "state" | "restart_required"> | null | undefined,
): boolean {
  if (!snapshot || snapshot.state === "error") return false;
  return Boolean(snapshot.restart_required || snapshot.state === "restart_required");
}

/**
 * Decide whether a completed update status should trigger an automatic desktop relaunch.
 * Only an active user-initiated "立即更新" (`trigger === "user_apply"`) that finishes with
 * `restart_required` in Electron with clean, idle settings may auto-relaunch.
 */
export function decidePostUpdateRelaunch(
  input: PostUpdateRelaunchInput,
): PostUpdateRelaunchDecision {
  if (input.trigger !== "user_apply") {
    return { action: "none", reason: "not_user_apply" };
  }
  if (!input.mounted || !input.generationMatches) {
    return { action: "none", reason: "stale_or_unmounted" };
  }
  if (!isUpdateRestartRequired(input.snapshot)) {
    return { action: "none", reason: "not_restart_required" };
  }
  if (!input.hasRelaunchBridge) {
    return {
      action: "manual_fallback",
      reason: "browser_mode",
      feedback: {
        ok: true,
        text: "更新已完成，当前运行在浏览器模式无法自动重启，请手动重启 MySky 应用以生效。",
      },
    };
  }
  if (input.dirtyCount > 0) {
    return {
      action: "manual_fallback",
      reason: "dirty_settings",
      feedback: {
        ok: false,
        text: "更新已完成，但当前有未保存的设置更改，未自动重启；请先保存或还原后再点击「立即重启生效」。",
      },
    };
  }
  if (input.settingsBusy) {
    return {
      action: "manual_fallback",
      reason: "settings_busy",
      feedback: {
        ok: false,
        text: "更新已完成，请等待当前设置操作完成后再点击「立即重启生效」。",
      },
    };
  }
  return {
    action: "auto_relaunch",
    feedback: {
      ok: true,
      text: "更新已完成，正在自动重启生效…",
    },
  };
}

export type AutoRelaunchOutcome =
  | "relaunched"
  | "cancelled"
  | "fallback_dirty"
  | "fallback_settings_busy"
  | "fallback_browser_mode"
  | "fallback_declined"
  | "fallback_error";

export interface ScheduleAutoRelaunchOptions {
  delayMs?: number;
  isActive: () => boolean;
  getDirtyCount: () => number;
  isSettingsBusy?: () => boolean;
  getRelaunchApp: () => (() => Promise<boolean>) | undefined;
  onFallback: (feedback: AutoRelaunchFeedback, outcome: AutoRelaunchOutcome) => void;
  setTimer?: (fn: () => void, ms: number) => unknown;
  clearTimer?: (handle: unknown) => void;
}

export interface AutoRelaunchHandle {
  cancel: () => void;
  done: Promise<AutoRelaunchOutcome>;
}

/**
 * Schedule a cancellable automatic relaunch after a short visible feedback delay.
 * Re-validates mount/generation, dirty draft state, settings busy state, and desktop bridge
 * right before invoking `relaunchApp()`, and gracefully falls back on `false` or errors.
 */
export function schedulePostUpdateAutoRelaunch(
  opts: ScheduleAutoRelaunchOptions,
): AutoRelaunchHandle {
  const delayMs =
    typeof opts.delayMs === "number" && Number.isFinite(opts.delayMs) && opts.delayMs >= 0
      ? opts.delayMs
      : DEFAULT_AUTO_RELAUNCH_DELAY_MS;
  const setTimer = opts.setTimer ?? ((fn, ms) => globalThis.setTimeout(fn, ms));
  const clearTimer =
    opts.clearTimer ??
    ((handle) => globalThis.clearTimeout(handle as ReturnType<typeof setTimeout>));

  let cancelled = false;
  let settled = false;
  let timerHandle: unknown = null;
  let resolveDone!: (outcome: AutoRelaunchOutcome) => void;

  const done = new Promise<AutoRelaunchOutcome>((resolve) => {
    resolveDone = resolve;
  });

  const finish = (outcome: AutoRelaunchOutcome) => {
    if (settled) return;
    settled = true;
    resolveDone(outcome);
  };

  const cancel = () => {
    if (cancelled) return;
    cancelled = true;
    if (timerHandle !== null) {
      clearTimer(timerHandle);
      timerHandle = null;
    }
    finish("cancelled");
  };

  const canProceed = () => !cancelled && opts.isActive();

  if (!canProceed()) {
    finish("cancelled");
    return { cancel, done };
  }

  const run = async () => {
    timerHandle = null;
    if (!canProceed()) {
      finish("cancelled");
      return;
    }
    if (opts.getDirtyCount() > 0) {
      opts.onFallback(
        {
          ok: false,
          text: "更新已完成，但检测到未保存的设置更改，已暂停自动重启；请先保存或还原后再点击「立即重启生效」。",
        },
        "fallback_dirty",
      );
      finish("fallback_dirty");
      return;
    }
    if (opts.isSettingsBusy?.()) {
      opts.onFallback(
        {
          ok: false,
          text: "更新已完成，请等待当前设置操作完成后再点击「立即重启生效」。",
        },
        "fallback_settings_busy",
      );
      finish("fallback_settings_busy");
      return;
    }
    const relaunchApp = opts.getRelaunchApp();
    if (typeof relaunchApp !== "function") {
      opts.onFallback(
        {
          ok: true,
          text: "更新已完成，当前运行在浏览器模式无法自动重启，请手动重启 MySky 应用以生效。",
        },
        "fallback_browser_mode",
      );
      finish("fallback_browser_mode");
      return;
    }
    try {
      const ok = await relaunchApp();
      if (!canProceed()) {
        finish("cancelled");
        return;
      }
      if (!ok) {
        opts.onFallback(
          {
            ok: false,
            text: "更新已完成，但自动重启未执行（当前可能有任务正在执行或存在未保存更改），请手动点击「立即重启生效」。",
          },
          "fallback_declined",
        );
        finish("fallback_declined");
        return;
      }
      finish("relaunched");
    } catch {
      if (!canProceed()) {
        finish("cancelled");
        return;
      }
      opts.onFallback(
        {
          ok: false,
          text: "更新已完成，但自动重启失败，请手动点击「立即重启生效」或手动重启 MySky。",
        },
        "fallback_error",
      );
      finish("fallback_error");
    }
  };

  timerHandle = setTimer(() => {
    void run();
  }, delayMs);

  return { cancel, done };
}

export interface CompleteApplyUpdateOptions {
  trigger: UpdateActionTrigger;
  snapshot: Pick<UpdateStatusSnapshot, "state" | "restart_required" | "message"> | null | undefined;
  delayMs?: number;
  isActive: () => boolean;
  getDirtyCount: () => number;
  isSettingsBusy?: () => boolean;
  getRelaunchApp: () => (() => Promise<boolean>) | undefined;
  setBusyRelaunching: () => void;
  clearBusyRelaunching: () => void;
  setFeedback: (feedback: AutoRelaunchFeedback) => void;
  setTimer?: (fn: () => void, ms: number) => unknown;
  clearTimer?: (handle: unknown) => void;
}

/**
 * Orchestrate post-`applyUpdate` UI state transitions and automatic relaunch scheduling.
 * Returns a cancellable handle when an auto-relaunch timer is armed, or `null` otherwise.
 */
export function completeApplyUpdateWithAutoRelaunch(
  opts: CompleteApplyUpdateOptions,
): AutoRelaunchHandle | null {
  const active = opts.isActive();
  const decision = decidePostUpdateRelaunch({
    trigger: opts.trigger,
    snapshot: opts.snapshot,
    hasRelaunchBridge: typeof opts.getRelaunchApp() === "function",
    dirtyCount: opts.getDirtyCount(),
    settingsBusy: Boolean(opts.isSettingsBusy?.()),
    mounted: active,
    generationMatches: active,
  });

  if (decision.action === "auto_relaunch") {
    opts.setBusyRelaunching();
    opts.setFeedback(decision.feedback);
    return schedulePostUpdateAutoRelaunch({
      delayMs: opts.delayMs,
      isActive: opts.isActive,
      getDirtyCount: opts.getDirtyCount,
      isSettingsBusy: opts.isSettingsBusy,
      getRelaunchApp: opts.getRelaunchApp,
      onFallback: (feedback) => {
        if (!opts.isActive()) return;
        opts.clearBusyRelaunching();
        opts.setFeedback(feedback);
      },
      setTimer: opts.setTimer,
      clearTimer: opts.clearTimer,
    });
  }

  if (decision.action === "manual_fallback") {
    opts.setFeedback(decision.feedback);
    return null;
  }

  if (opts.trigger === "user_apply" && active && !isUpdateRestartRequired(opts.snapshot)) {
    opts.setFeedback({ ok: true, text: opts.snapshot?.message || "已同步最新版本。" });
  }
  return null;
}
