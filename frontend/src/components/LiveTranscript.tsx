import { useEffect, useRef } from "react";
import type { TranscriptItem } from "../types/voice";

interface LiveTranscriptProps {
  items: TranscriptItem[];
}

export function LiveTranscript({ items }: LiveTranscriptProps) {
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [items]);

  if (items.length === 0) {
    return (
      <div className="flex h-full min-h-[180px] flex-col items-center justify-center text-center text-slate-400">
        <p className="text-sm font-medium text-slate-300">
          Live Telugu / Tenglish Subtitles
        </p>
        <p className="mt-1 max-w-sm text-xs text-slate-400">
          Press <span className="font-semibold text-teal-400">Start Call</span> and say{" "}
          <span className="text-slate-200">"నమస్కారం"</span> or{" "}
          <span className="text-slate-200">"Hello"</span> naturally. You can interrupt at any time.
        </p>
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-3">
      {items.map((item) => {
        const isUser = item.role === "user";
        return (
          <div
            key={`${item.id}-${item.role}`}
            className={`flex flex-col ${isUser ? "items-end" : "items-start"}`}
          >
            <span className="mb-1 text-[11px] font-medium uppercase tracking-wider text-slate-400">
              {isUser ? "మీరు (You)" : "మత్స్య ఆసరా (Matsya Aasara)"}
            </span>
            <div
              className={`max-w-[85%] rounded-2xl px-4 py-2.5 text-sm leading-relaxed ${
                isUser
                  ? "bg-teal-600/25 text-teal-50 border border-teal-500/30"
                  : "bg-slate-800/90 text-slate-100 border border-slate-700/70"
              } ${!item.isFinal ? "opacity-80 italic" : ""}`}
            >
              {item.text}
            </div>
          </div>
        );
      })}
      <div ref={bottomRef} />
    </div>
  );
}
