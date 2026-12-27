import type { CallState } from "../types/voice";

interface AudioWaveformProps {
  audioLevel: number;
  callState: CallState;
  isMuted: boolean;
}

const BAR_WEIGHTS = [0.35, 0.55, 0.8, 1.0, 0.9, 0.65, 1.0, 0.75, 0.5, 0.35];

export function AudioWaveform({ audioLevel, callState, isMuted }: AudioWaveformProps) {
  const isSpeaking = callState === "speaking";
  const isListening = callState === "listening" && !isMuted;
  const isThinking = callState === "thinking";

  const barColor = isSpeaking
    ? "bg-amber-400"
    : isThinking
    ? "bg-sky-400"
    : isListening
    ? "bg-teal-400"
    : "bg-slate-600";

  return (
    <div
      className="flex h-16 items-center justify-center gap-1.5"
      aria-label="Audio activity indicator"
    >
      {BAR_WEIGHTS.map((weight, idx) => {
        let heightPct = 18;
        if (isSpeaking) {
          heightPct = 28 + Math.round(weight * 58);
        } else if (isThinking) {
          heightPct = idx % 2 === 0 ? 35 : 22;
        } else if (isListening) {
          heightPct = Math.max(16, Math.min(95, 16 + Math.round(audioLevel * weight * 85)));
        }

        return (
          <div
            key={idx}
            className={`w-2 rounded-full transition-all duration-100 ${barColor} ${
              isSpeaking || isThinking ? "animate-pulse" : ""
            }`}
            style={{ height: `${heightPct}%` }}
          />
        );
      })}
    </div>
  );
}
