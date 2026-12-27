export type CallState =
  | "idle"
  | "connecting"
  | "listening"
  | "thinking"
  | "speaking"
  | "reconnecting"
  | "ended"
  | "error";

export type ConnectionStatus = "disconnected" | "connecting" | "connected" | "reconnecting";

export interface TranscriptItem {
  id: string;
  role: "user" | "assistant";
  text: string;
  isFinal: boolean;
  timestamp: number;
}

export interface HealthInfo {
  status: string;
  sarvam_configured: boolean;
  groq_configured: boolean;
  stt_model: string;
  tts_model: string;
  llm_model: string;
}
