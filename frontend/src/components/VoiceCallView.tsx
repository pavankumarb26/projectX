import { useState } from "react";
import {
  AlertTriangle,
  Captions,
  Mic,
  MicOff,
  Phone,
  PhoneOff,
  Radio,
  Volume2,
  VolumeX,
} from "lucide-react";
import { useVoiceCall } from "../hooks/useVoiceCall";
import type { AssistanceActionPlan, CaseStateData } from "../types/case";
import type { CallState, HealthInfo } from "../types/voice";
import { AudioWaveform } from "./AudioWaveform";
import { LiveTranscript } from "./LiveTranscript";

interface VoiceCallViewProps {
  health: HealthInfo | null;
  token?: string | null;
  caseId?: string | null;
  onSessionReady?: (caseId: string, sessionId: string) => void;
  onCaseUpdate?: (caseState: CaseStateData) => void;
  onActionPlanUpdate?: (plan: AssistanceActionPlan) => void;
}

const STATE_LABELS: Record<CallState, { en: string; te: string; badgeClass: string }> = {
  idle: {
    en: "Ready to Call",
    te: "మాట్లాడటానికి సిద్ధంగా ఉంది",
    badgeClass: "bg-slate-800 text-slate-300 border-slate-700",
  },
  connecting: {
    en: "Connecting...",
    te: "కనెక్ట్ అవుతోంది...",
    badgeClass: "bg-sky-500/15 text-sky-300 border-sky-500/30",
  },
  listening: {
    en: "Listening",
    te: "వింటున్నాను...",
    badgeClass: "bg-teal-500/15 text-teal-300 border-teal-500/30",
  },
  thinking: {
    en: "Thinking",
    te: "ఆలోచిస్తున్నాను...",
    badgeClass: "bg-sky-500/15 text-sky-300 border-sky-500/30",
  },
  speaking: {
    en: "Speaking (interrupt anytime)",
    te: "మాట్లాడుతున్నాను...",
    badgeClass: "bg-amber-500/15 text-amber-300 border-amber-500/30",
  },
  reconnecting: {
    en: "Reconnecting...",
    te: "మళ్ళీ కనెక్ట్ అవుతోంది...",
    badgeClass: "bg-amber-500/15 text-amber-300 border-amber-500/30",
  },
  ended: {
    en: "Call Ended",
    te: "కాల్ ముగిసింది",
    badgeClass: "bg-slate-800 text-slate-300 border-slate-700",
  },
  error: {
    en: "Connection Error",
    te: "సమస్య వచ్చింది",
    badgeClass: "bg-rose-500/15 text-rose-300 border-rose-500/30",
  },
};

export function VoiceCallView({
  health,
  token,
  caseId,
  onSessionReady,
  onCaseUpdate,
  onActionPlanUpdate,
}: VoiceCallViewProps) {
  const {
    callState,
    connectionStatus,
    isMuted,
    isSpeakerMuted,
    audioLevel,
    transcripts,
    errorMessage,
    startCall,
    endCall,
    toggleMute,
    toggleSpeakerMute,
    clearTranscripts,
  } = useVoiceCall({
    token,
    caseId,
    onSessionReady,
    onCaseUpdate,
    onActionPlanUpdate,
  });

  const [showSubtitles, setShowSubtitles] = useState(true);

  const isCallActive =
    callState === "connecting" ||
    callState === "listening" ||
    callState === "thinking" ||
    callState === "speaking" ||
    callState === "reconnecting";

  const stateMeta = STATE_LABELS[callState];
  const missingKeys =
    health && (!health.sarvam_configured || !health.groq_configured);

  return (
    <div className="mx-auto flex w-full max-w-3xl flex-col gap-5">
      {missingKeys && (
        <div className="flex items-start gap-3 rounded-xl border border-amber-500/40 bg-amber-500/10 p-4 text-sm text-amber-200">
          <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-400" />
          <div>
            <p className="font-semibold">Backend API credentials required</p>
            <p className="mt-1 text-xs text-amber-200/80">
              {!health?.sarvam_configured && "SARVAM_API_KEY is missing. "}
              {!health?.groq_configured && "GROQ_API_KEY is missing. "}
              Add them to your <code className="rounded bg-amber-950/60 px-1 py-0.5">.env</code> file and restart the backend to enable live Telugu voice calls.
            </p>
          </div>
        </div>
      )}

      {/* Main Call Card */}
      <section className="rounded-3xl border border-slate-800 bg-slate-900/80 p-6 shadow-2xl backdrop-blur sm:p-8">
        {/* Status Bar */}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div
            className={`inline-flex items-center gap-2 rounded-full border px-3.5 py-1 text-xs font-medium ${stateMeta.badgeClass}`}
          >
            <span
              className={`h-2 w-2 rounded-full ${
                callState === "listening"
                  ? "bg-teal-400 animate-ping"
                  : callState === "speaking"
                  ? "bg-amber-400 animate-pulse"
                  : callState === "thinking" || callState === "connecting"
                  ? "bg-sky-400 animate-pulse"
                  : callState === "error"
                  ? "bg-rose-400"
                  : "bg-slate-400"
              }`}
            />
            <span>{stateMeta.en}</span>
            <span className="text-slate-400">•</span>
            <span>{stateMeta.te}</span>
          </div>

          <div className="inline-flex items-center gap-1.5 text-xs text-slate-400">
            <Radio
              className={`h-3.5 w-3.5 ${
                connectionStatus === "connected"
                  ? "text-teal-400"
                  : connectionStatus === "connecting"
                  ? "text-sky-400"
                  : "text-slate-500"
              }`}
            />
            <span className="capitalize">{connectionStatus}</span>
          </div>
        </div>

        {/* Waveform & Call Action */}
        <div className="my-7 flex flex-col items-center gap-6">
          <div className="w-full max-w-md rounded-2xl border border-slate-800/80 bg-slate-950/60 px-6 py-4">
            <AudioWaveform
              audioLevel={audioLevel}
              callState={callState}
              isMuted={isMuted}
            />
          </div>

          {!isCallActive ? (
            <button
              type="button"
              onClick={() => void startCall()}
              className="group flex items-center gap-3 rounded-full bg-teal-500 px-8 py-4 text-base font-semibold text-slate-950 shadow-lg shadow-teal-500/25 transition hover:bg-teal-400 focus:outline-none focus:ring-4 focus:ring-teal-500/40 active:scale-[0.98]"
            >
              <Phone className="h-5 w-5 transition-transform group-hover:rotate-12" />
              <span>Start Call</span>
              <span className="text-sm font-medium text-slate-900/80">
                (కాల్ ప్రారంభించండి)
              </span>
            </button>
          ) : (
            <div className="flex flex-wrap items-center justify-center gap-3">
              <button
                type="button"
                onClick={toggleMute}
                className={`flex items-center gap-2 rounded-full border px-5 py-3 text-sm font-medium transition ${
                  isMuted
                    ? "border-rose-500/40 bg-rose-500/15 text-rose-200 hover:bg-rose-500/25"
                    : "border-slate-700 bg-slate-800 text-slate-200 hover:bg-slate-700"
                }`}
                aria-label={isMuted ? "Unmute microphone" : "Mute microphone"}
              >
                {isMuted ? (
                  <>
                    <MicOff className="h-4 w-4" />
                    <span>Muted</span>
                  </>
                ) : (
                  <>
                    <Mic className="h-4 w-4 text-teal-400" />
                    <span>Mute</span>
                  </>
                )}
              </button>

              <button
                type="button"
                onClick={toggleSpeakerMute}
                className={`flex items-center gap-2 rounded-full border px-5 py-3 text-sm font-medium transition ${
                  isSpeakerMuted
                    ? "border-amber-500/40 bg-amber-500/15 text-amber-200 hover:bg-amber-500/25"
                    : "border-slate-700 bg-slate-800 text-slate-200 hover:bg-slate-700"
                }`}
                aria-label={isSpeakerMuted ? "Unmute speaker" : "Mute speaker"}
              >
                {isSpeakerMuted ? (
                  <>
                    <VolumeX className="h-4 w-4" />
                    <span>Speaker Off</span>
                  </>
                ) : (
                  <>
                    <Volume2 className="h-4 w-4 text-teal-400" />
                    <span>Speaker</span>
                  </>
                )}
              </button>

              <button
                type="button"
                onClick={endCall}
                className="flex items-center gap-2 rounded-full bg-rose-600 px-6 py-3 text-sm font-semibold text-white shadow-lg shadow-rose-600/25 transition hover:bg-rose-500 focus:outline-none focus:ring-4 focus:ring-rose-500/40"
              >
                <PhoneOff className="h-4 w-4" />
                <span>End Call</span>
              </button>
            </div>
          )}
        </div>

        {errorMessage && (
          <div className="mt-2 rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
            {errorMessage}
          </div>
        )}
      </section>

      {/* Live Subtitles / Transcript Panel */}
      <section className="rounded-3xl border border-slate-800 bg-slate-900/60 p-5 sm:p-6">
        <div className="mb-4 flex items-center justify-between">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-200">
            <Captions className="h-4 w-4 text-teal-400" />
            <span>Live Subtitles</span>
          </div>
          <div className="flex items-center gap-2">
            {transcripts.length > 0 && (
              <button
                type="button"
                onClick={clearTranscripts}
                className="rounded-lg px-2.5 py-1 text-xs text-slate-400 transition hover:bg-slate-800 hover:text-slate-200"
              >
                Clear
              </button>
            )}
            <button
              type="button"
              onClick={() => setShowSubtitles((s) => !s)}
              className="rounded-lg border border-slate-700 bg-slate-800/80 px-2.5 py-1 text-xs text-slate-300 transition hover:bg-slate-700"
            >
              {showSubtitles ? "Hide" : "Show"}
            </button>
          </div>
        </div>

        {showSubtitles && (
          <div className="max-h-80 overflow-y-auto pr-1">
            <LiveTranscript items={transcripts} />
          </div>
        )}
      </section>
    </div>
  );
}
