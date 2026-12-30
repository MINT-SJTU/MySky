import type React from "react";
import { humanizeNoticeText } from "../shared/copy";
import type { ConfirmRequest, NoticeItem } from "../shared/types";
import { DismissGlyph, LevelBars } from "./Glyphs";
import type { VoiceActivityPhase } from "./hudHelpers";

export interface HudSheetsProps {
  isOpen: boolean;
  confirmReq: ConfirmRequest | null;
  rejectRef: React.RefObject<HTMLButtonElement>;
  onReplyConfirm: (requestId: string, approved: boolean) => void;
  dispatchError: string;
  onDismissDispatchError: () => void;
  showNoticeSheet: boolean;
  notice: NoticeItem | null;
  noticeText: string;
  onDismissNotice: () => void;
  showExpandedToast: boolean;
  toastText: string;
  toastTone: "info" | "warn" | "error";
  onClearToast: () => void;
  voiceActive: boolean;
  voicePhase?: VoiceActivityPhase;
  micStarting: boolean;
  drainingReopen?: boolean;
  micOn: boolean;
  audioLevel: number;
  expandedVoiceText: string;
}

const VOICE_PHASE_TAGS: Record<VoiceActivityPhase, string> = {
  off: "",
  connecting: "连接中",
  listening: "聆听",
  speaking: "收音",
  barge_in: "打断",
};

export function HudSheets(p: HudSheetsProps) {
  const { isOpen, confirmReq, dispatchError, voiceActive, voicePhase = "listening", drainingReopen = false } = p;
  const showErrorAlertToast = Boolean(p.toastTone === "error" && p.toastText && !confirmReq && !dispatchError);
  if (!isOpen && !showErrorAlertToast) return null;

  return (
    <>
      {isOpen && confirmReq && (
        <div className="ms-sheet confirm">
          <div className="ms-sheet-title">
            <span className="ms-confirm-dot" aria-hidden="true" />
            <span>需要确认 · {humanizeNoticeText(confirmReq.describe) || confirmReq.describe}</span>
          </div>
          {confirmReq.reason && <div className="ms-sheet-sub">{humanizeNoticeText(confirmReq.reason)}</div>}
          <div className="ms-confirm-actions">
            <button ref={p.rejectRef} type="button" className="ms-btn ghost" onClick={() => p.onReplyConfirm(confirmReq.request_id, false)}>
              拒绝 (N)
            </button>
            <button type="button" className="ms-btn primary" onClick={() => p.onReplyConfirm(confirmReq.request_id, true)}>
              允许 (Y)
            </button>
          </div>
        </div>
      )}

      {isOpen && !confirmReq && dispatchError && (
        <div className="ms-sheet error dismissible" role="alert">
          <span className="ms-whisper-text">{humanizeNoticeText(dispatchError, { ok: false, kind: "error" })}</span>
          <button type="button" className="ms-sheet-close" title="关闭提示" onClick={p.onDismissDispatchError}>
            <DismissGlyph size={10} />
          </button>
        </div>
      )}

      {isOpen && p.showNoticeSheet && p.notice && (
        <div className={`ms-sheet whisper ${p.notice.kind} ${p.notice.kind === "error" ? "dismissible" : ""}`}>
          <span className="ms-whisper-text">{p.noticeText}</span>
          {p.notice.kind === "error" && (
            <button type="button" className="ms-sheet-close" title="关闭提示" onClick={p.onDismissNotice}>
              <DismissGlyph size={10} />
            </button>
          )}
        </div>
      )}

      {(showErrorAlertToast || p.showExpandedToast) && (
        <div className={`ms-sheet whisper ${p.toastTone} dismissible`} role={p.toastTone === "error" ? "alert" : "status"}>
          <span className="ms-whisper-text">{p.toastText}</span>
          <button type="button" className="ms-sheet-close" title="关闭提示" onClick={p.onClearToast}>
            <DismissGlyph size={10} />
          </button>
        </div>
      )}

      {isOpen && !confirmReq && !dispatchError && voiceActive && (
        <div className="ms-sheet whisper voice" data-voice-phase={voicePhase}>
          <LevelBars level={p.audioLevel} connecting={p.micStarting && !p.micOn} />
          {VOICE_PHASE_TAGS[voicePhase] && <span className="ms-voice-tag">{VOICE_PHASE_TAGS[voicePhase]}</span>}
          <span className="ms-whisper-text">{drainingReopen ? "上一句识别中，暂未收音…" : p.expandedVoiceText}</span>
        </div>
      )}
    </>
  );
}
