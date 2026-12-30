import { useRef } from "react";
import type React from "react";
import type { ConfirmRequest, EngineState } from "../shared/types";
import { DismissGlyph, HaltGlyph, LevelBars, MenuGlyph, SubmitGlyph, TraceGlyph, VoiceGlyph } from "./Glyphs";
import type { HudMood, HudVisualTone, VoiceActivityPhase } from "./hudHelpers";

export interface HudPillProps {
  isOpen: boolean;
  isCollapsedActive: boolean;
  mood: HudMood;
  visualTone: HudVisualTone;
  voicePhase?: VoiceActivityPhase;
  engineState: EngineState;
  statusActive: boolean;
  hasPendingStart: boolean;
  connected: boolean;
  confirmReq: ConfirmRequest | null;
  canStopTask: boolean;
  voiceActive: boolean;
  micStarting: boolean;
  drainingReopen?: boolean;
  micOn: boolean;
  micDisabled: boolean;
  voiceHotkeyLabel?: string;
  audioLevel: number;
  briefText: string;
  input: string;
  inputRef: React.RefObject<HTMLInputElement>;
  onInputChange: (value: string) => void;
  onSubmit: () => void;
  onStop: () => void;
  onToggleVoice: () => void;
  onOpenMenu: (e?: React.MouseEvent) => void;
  onCollapse: () => void;
  onExpandCollapsed: () => void;
  onDragStart: (e: React.PointerEvent<HTMLElement>) => void;
  onDragMove: (e: React.PointerEvent<HTMLElement>) => void;
  onDragEnd: (e: React.PointerEvent<HTMLElement>, onClick?: () => void) => void;
}

export function HudPill(p: HudPillProps) {
  const voicePhase = p.voicePhase ?? "off";
  const drainingReopen = p.drainingReopen ?? false;
  const toggleDotDownRef = useRef(false);
  const hotkeySuffix = p.voiceHotkeyLabel ? ` (${p.voiceHotkeyLabel})` : "";
  const micAriaLabel = drainingReopen ? "取消重开" : p.voiceActive ? "关闭麦克风" : "语音输入";
  const micTitle = drainingReopen ? "取消重开" : p.voiceActive ? `关闭麦克风${hotkeySuffix}` : `语音输入${hotkeySuffix}`;
  const showCollapsedWave = !p.isOpen && p.voiceActive;
  const showCollapsedSpinner =
    !p.isOpen && !p.voiceActive && p.visualTone !== "barge_in" && ((p.statusActive && p.engineState === "running") || p.hasPendingStart);
  const leadingKind = showCollapsedWave ? "wave" : showCollapsedSpinner ? "spinner" : "dot";
  const pillModeClass = p.isOpen ? "expanded" : p.isCollapsedActive ? "collapsed active-bar" : "collapsed compact";

  return (
    <div
      className={`ms-pill ${pillModeClass} ${p.mood}`}
      data-tone={p.visualTone}
      data-voice-phase={voicePhase}
      onPointerDown={(e) => {
        toggleDotDownRef.current = Boolean(p.isOpen && !p.confirmReq && (e.target as HTMLElement).closest(".ms-leading.toggleable"));
        p.onDragStart(e);
      }}
      onPointerMove={p.onDragMove}
      onPointerUp={(e) => {
        const clickedToggle =
          toggleDotDownRef.current || Boolean(p.isOpen && !p.confirmReq && (e.target as HTMLElement).closest(".ms-leading.toggleable"));
        toggleDotDownRef.current = false;
        p.onDragEnd(e, p.isOpen ? (clickedToggle ? p.onCollapse : undefined) : p.onExpandCollapsed);
      }}
      onPointerCancel={() => {
        toggleDotDownRef.current = false;
      }}
      title={p.isOpen ? "拖动移动 · 点击圆点收起 · 右键菜单" : "点击输入 · 拖动移动 · 右键菜单"}
    >
      <span
        className={`ms-leading${p.isOpen && !p.confirmReq ? " toggleable" : ""}`}
        data-kind={leadingKind}
        title={p.isOpen && !p.confirmReq ? "收起胶囊 (Esc)" : undefined}
      >
        <span key={leadingKind} className="ms-leading-glyph">
          {showCollapsedWave ? (
            <LevelBars level={p.audioLevel} connecting={p.micStarting && !p.micOn} />
          ) : showCollapsedSpinner ? (
            <span className="ms-spinner" aria-hidden="true" />
          ) : (
            <span className={`ms-dot ${p.mood}`} data-tone={p.visualTone} />
          )}
        </span>
      </span>

      {p.isOpen ? (
        <div className="ms-expanded-body">
          <form
            className="ms-form"
            onSubmit={(e) => {
              e.preventDefault();
              p.onSubmit();
            }}
          >
            <input
              ref={p.inputRef}
              className="ms-input"
              value={p.input}
              onChange={(e) => p.onInputChange(e.target.value)}
              placeholder={p.engineState === "waiting_user" ? "补充说明，回车继续…" : p.statusActive ? "中途改指令…" : "输入指令，回车执行…"}
              disabled={!p.connected}
            />
            {p.canStopTask && (
              <button type="button" className="ms-icon-btn danger" title="停止" onClick={p.onStop}>
                <HaltGlyph />
              </button>
            )}
            <button
              type="button"
              className={`ms-icon-btn ${p.voiceActive ? "recording" : ""}`}
              onClick={p.onToggleVoice}
              disabled={p.micDisabled}
              aria-label={micAriaLabel}
              title={micTitle}
            >
              <VoiceGlyph size={14} />
            </button>
            {p.input.trim() ? (
              <button key="send" type="submit" className="ms-send-btn" disabled={!p.connected} title="发送">
                <SubmitGlyph size={13} />
              </button>
            ) : (
              <span key="tools" className="ms-trailing-tools">
                {window.myskyDesktop && (
                  <button type="button" className="ms-icon-btn subtle" onClick={() => window.myskyDesktop?.openTrace()} title="模型返回日志">
                    <TraceGlyph size={14} />
                  </button>
                )}
                <button
                  type="button"
                  className="ms-icon-btn subtle"
                  onClick={p.onOpenMenu}
                  onContextMenu={p.onOpenMenu}
                  title="更多选项（日志 / 设置 / 置顶 / 录制 / 退出）"
                >
                  <MenuGlyph size={14} />
                </button>
                {!p.confirmReq && (
                  <button type="button" className="ms-icon-btn subtle" onClick={p.onCollapse} title="收起 (Esc)">
                    <DismissGlyph size={11} />
                  </button>
                )}
              </span>
            )}
          </form>
        </div>
      ) : (
        <div className={`ms-collapsed-body ${p.isCollapsedActive ? "active" : "compact"}`}>
          {p.isCollapsedActive ? (
            <>
              <span className="ms-live-text">{p.briefText}</span>
              {p.canStopTask ? (
                <button type="button" className="ms-mini-act danger" onClick={p.onStop} title="停止">
                  <HaltGlyph />
                </button>
              ) : p.voiceActive ? (
                <button
                  type="button"
                  className="ms-mini-act"
                  onClick={p.onToggleVoice}
                  aria-label={drainingReopen ? "取消重开" : "关闭麦克风"}
                  title={drainingReopen ? "取消重开" : "闭麦"}
                >
                  <DismissGlyph size={11} />
                </button>
              ) : (
                <button type="button" className="ms-mic-trigger" onClick={p.onToggleVoice} disabled={p.micDisabled} title={`语音输入${hotkeySuffix}`}>
                  <VoiceGlyph size={14} />
                </button>
              )}
            </>
          ) : (
            <>
              <span className="ms-divider" />
              <button
                type="button"
                className={`ms-mic-trigger${p.voiceActive ? " recording" : ""}`}
                onClick={p.onToggleVoice}
                disabled={p.micDisabled}
                aria-label={micAriaLabel}
                title={micTitle}
              >
                <VoiceGlyph size={14} />
              </button>
            </>
          )}
        </div>
      )}
    </div>
  );
}
