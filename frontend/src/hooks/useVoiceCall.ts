import { useCallback, useEffect, useRef, useState } from "react";
import type { AssistanceActionPlan, CaseStateData } from "../types/case";
import type { CallState, ConnectionStatus, TranscriptItem } from "../types/voice";

export interface UseVoiceCallOptions {
  token?: string | null;
  caseId?: string | null;
  onSessionReady?: (caseId: string, sessionId: string) => void;
  onCaseUpdate?: (caseState: CaseStateData) => void;
  onActionPlanUpdate?: (plan: AssistanceActionPlan) => void;
}

const TARGET_INPUT_SAMPLE_RATE = 16000;
const DEFAULT_OUTPUT_SAMPLE_RATE = 22050;
const BARGE_IN_RMS_THRESHOLD = 0.055;
const BARGE_IN_HOLD_FRAMES = 3; // ~120-180ms of sustained speech

function downsampleToInt16(input: Float32Array, inputSampleRate: number, targetSampleRate: number): Int16Array {
  if (inputSampleRate === targetSampleRate) {
    const out = new Int16Array(input.length);
    for (let i = 0; i < input.length; i++) {
      const s = Math.max(-1, Math.min(1, input[i]));
      out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    return out;
  }

  const ratio = inputSampleRate / targetSampleRate;
  const newLength = Math.floor(input.length / ratio);
  const out = new Int16Array(newLength);
  let offsetResult = 0;
  let offsetBuffer = 0;

  while (offsetResult < out.length) {
    const nextOffsetBuffer = Math.round((offsetResult + 1) * ratio);
    let accum = 0;
    let count = 0;
    for (let i = offsetBuffer; i < nextOffsetBuffer && i < input.length; i++) {
      accum += input[i];
      count++;
    }
    const avg = count > 0 ? accum / count : 0;
    const clamped = Math.max(-1, Math.min(1, avg));
    out[offsetResult] = clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff;
    offsetResult++;
    offsetBuffer = nextOffsetBuffer;
  }
  return out;
}

function computeRms(samples: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < samples.length; i++) {
    sum += samples[i] * samples[i];
  }
  return Math.sqrt(sum / samples.length);
}

export function useVoiceCall(options: UseVoiceCallOptions = {}) {
  const { token, caseId, onSessionReady, onCaseUpdate, onActionPlanUpdate } = options;
  const [callState, setCallState] = useState<CallState>("idle");
  const [connectionStatus, setConnectionStatus] = useState<ConnectionStatus>("disconnected");
  const [isMuted, setIsMuted] = useState(false);
  const [isSpeakerMuted, setIsSpeakerMuted] = useState(false);
  const [audioLevel, setAudioLevel] = useState(0);
  const [transcripts, setTranscripts] = useState<TranscriptItem[]>([]);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const wsRef = useRef<WebSocket | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const captureCtxRef = useRef<AudioContext | null>(null);
  const processorRef = useRef<ScriptProcessorNode | null>(null);

  const playbackCtxRef = useRef<AudioContext | null>(null);
  const gainNodeRef = useRef<GainNode | null>(null);
  const nextPlayTimeRef = useRef<number>(0);
  const activeSourcesRef = useRef<Set<AudioBufferSourceNode>>(new Set());
  const outputSampleRateRef = useRef<number>(DEFAULT_OUTPUT_SAMPLE_RATE);

  const callStateRef = useRef<CallState>("idle");
  const isMutedRef = useRef(false);
  const isSpeakerMutedRef = useRef(false);
  const bargeInFramesRef = useRef(0);
  const intentionalEndRef = useRef(false);
  const pingIntervalRef = useRef<number | null>(null);

  useEffect(() => {
    callStateRef.current = callState;
  }, [callState]);

  useEffect(() => {
    isMutedRef.current = isMuted;
  }, [isMuted]);

  useEffect(() => {
    isSpeakerMutedRef.current = isSpeakerMuted;
    if (gainNodeRef.current && playbackCtxRef.current) {
      gainNodeRef.current.gain.setValueAtTime(
        isSpeakerMuted ? 0 : 1,
        playbackCtxRef.current.currentTime
      );
    }
  }, [isSpeakerMuted]);

  const stopPlayback = useCallback(() => {
    activeSourcesRef.current.forEach((src) => {
      try {
        src.stop();
        src.disconnect();
      } catch {
        // ignore already stopped sources
      }
    });
    activeSourcesRef.current.clear();
    if (playbackCtxRef.current) {
      nextPlayTimeRef.current = playbackCtxRef.current.currentTime;
    } else {
      nextPlayTimeRef.current = 0;
    }
  }, []);

  const enqueuePcmPlayback = useCallback((arrayBuffer: ArrayBuffer) => {
    const ctx = playbackCtxRef.current;
    const gain = gainNodeRef.current;
    if (!ctx || !gain) return;

    if (ctx.state === "suspended") {
      void ctx.resume();
    }

    const int16 = new Int16Array(arrayBuffer);
    if (int16.length === 0) return;

    const float32 = new Float32Array(int16.length);
    for (let i = 0; i < int16.length; i++) {
      float32[i] = int16[i] / 32768;
    }

    const sampleRate = outputSampleRateRef.current;
    const audioBuffer = ctx.createBuffer(1, float32.length, sampleRate);
    audioBuffer.copyToChannel(float32, 0);

    const source = ctx.createBufferSource();
    source.buffer = audioBuffer;
    source.connect(gain);

    const now = ctx.currentTime;
    const startAt = Math.max(now + 0.015, nextPlayTimeRef.current);
    source.start(startAt);
    nextPlayTimeRef.current = startAt + audioBuffer.duration;

    activeSourcesRef.current.add(source);
    source.onended = () => {
      activeSourcesRef.current.delete(source);
    };
  }, []);

  const cleanupAudio = useCallback(() => {
    stopPlayback();

    if (processorRef.current) {
      processorRef.current.disconnect();
      processorRef.current.onaudioprocess = null;
      processorRef.current = null;
    }
    if (captureCtxRef.current) {
      void captureCtxRef.current.close();
      captureCtxRef.current = null;
    }
    if (playbackCtxRef.current) {
      void playbackCtxRef.current.close();
      playbackCtxRef.current = null;
      gainNodeRef.current = null;
    }
    if (mediaStreamRef.current) {
      mediaStreamRef.current.getTracks().forEach((t) => t.stop());
      mediaStreamRef.current = null;
    }
    setAudioLevel(0);
  }, [stopPlayback]);

  const upsertTranscript = useCallback(
    (role: "user" | "assistant", text: string, isFinal: boolean, turnId: string) => {
      const id = turnId || `${role}-${Date.now()}`;
      setTranscripts((prev) => {
        const idx = prev.findIndex((item) => item.id === id && item.role === role);
        if (idx !== -1) {
          const updated = [...prev];
          updated[idx] = {
            ...updated[idx],
            text,
            isFinal,
          };
          return updated;
        }
        return [
          ...prev,
          {
            id,
            role,
            text,
            isFinal,
            timestamp: Date.now(),
          },
        ];
      });
    },
    []
  );

  const endCall = useCallback(() => {
    intentionalEndRef.current = true;
    if (pingIntervalRef.current !== null) {
      window.clearInterval(pingIntervalRef.current);
      pingIntervalRef.current = null;
    }
    if (wsRef.current) {
      try {
        if (wsRef.current.readyState === WebSocket.OPEN) {
          wsRef.current.send(JSON.stringify({ type: "end_call" }));
        }
        wsRef.current.close();
      } catch {
        // ignore
      }
      wsRef.current = null;
    }
    cleanupAudio();
    setConnectionStatus("disconnected");
    setCallState("ended");
    setIsMuted(false);
  }, [cleanupAudio]);

  const startCall = useCallback(async () => {
    setErrorMessage(null);
    intentionalEndRef.current = false;
    setCallState("connecting");
    setConnectionStatus("connecting");

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      mediaStreamRef.current = stream;

      const captureCtx = new AudioContext();
      captureCtxRef.current = captureCtx;

      const playbackCtx = new AudioContext({ sampleRate: DEFAULT_OUTPUT_SAMPLE_RATE });
      playbackCtxRef.current = playbackCtx;
      const gain = playbackCtx.createGain();
      gain.gain.value = isSpeakerMutedRef.current ? 0 : 1;
      gain.connect(playbackCtx.destination);
      gainNodeRef.current = gain;

      const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
      const query = token ? `?token=${encodeURIComponent(token)}` : "";
      const wsUrl = `${protocol}//${window.location.host}/ws/voice${query}`;
      const ws = new WebSocket(wsUrl);
      ws.binaryType = "arraybuffer";
      wsRef.current = ws;

      ws.onopen = () => {
        setConnectionStatus("connected");
        ws.send(
          JSON.stringify({
            type: "start_call",
            ...(caseId ? { case_id: caseId } : {}),
          })
        );

        pingIntervalRef.current = window.setInterval(() => {
          if (ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({ type: "ping" }));
          }
        }, 15000);
      };

      ws.onmessage = (event) => {
        if (event.data instanceof ArrayBuffer) {
          enqueuePcmPlayback(event.data);
          return;
        }

        try {
          const msg = JSON.parse(event.data as string);
          switch (msg.type) {
            case "state":
              setCallState(msg.state as CallState);
              break;
            case "transcript":
              upsertTranscript(
                msg.role,
                msg.text,
                Boolean(msg.is_final),
                msg.turn_id || ""
              );
              break;
            case "tts_start":
              outputSampleRateRef.current = msg.sample_rate || DEFAULT_OUTPUT_SAMPLE_RATE;
              break;
            case "barge_in":
              stopPlayback();
              break;
            case "session_ready":
              if (msg.case_id && onSessionReady) {
                onSessionReady(msg.case_id, msg.session_id || "");
              }
              break;
            case "case_state":
              if (msg.case && onCaseUpdate) {
                onCaseUpdate(msg.case as CaseStateData);
              }
              break;
            case "action_plan":
              if (msg.action_plan && onActionPlanUpdate) {
                onActionPlanUpdate(msg.action_plan as AssistanceActionPlan);
              }
              break;
            case "error":
              setErrorMessage(msg.message || "Voice service error");
              if (!msg.recoverable) {
                setCallState("error");
              }
              break;
            default:
              break;
          }
        } catch {
          // ignore malformed JSON
        }
      };

      ws.onerror = () => {
        setErrorMessage("WebSocket connection error. Check that the backend server is running.");
      };

      ws.onclose = () => {
        if (pingIntervalRef.current !== null) {
          window.clearInterval(pingIntervalRef.current);
          pingIntervalRef.current = null;
        }
        setConnectionStatus("disconnected");
        if (!intentionalEndRef.current) {
          cleanupAudio();
          setCallState((prev) => (prev === "error" ? "error" : "ended"));
        }
      };

      // Start continuous mic capture
      const source = captureCtx.createMediaStreamSource(stream);
      const processor = captureCtx.createScriptProcessor(2048, 1, 1);
      processorRef.current = processor;

      processor.onaudioprocess = (e) => {
        const inputData = e.inputBuffer.getChannelData(0);
        const rms = computeRms(inputData);
        const normalizedLevel = isMutedRef.current ? 0 : Math.min(1, rms * 6);
        setAudioLevel(normalizedLevel);

        if (isMutedRef.current) {
          bargeInFramesRef.current = 0;
          return;
        }

        // Fast client-side barge-in detection when AI is speaking or thinking
        if (callStateRef.current === "speaking" || callStateRef.current === "thinking") {
          if (rms >= BARGE_IN_RMS_THRESHOLD) {
            bargeInFramesRef.current += 1;
            if (bargeInFramesRef.current >= BARGE_IN_HOLD_FRAMES) {
              bargeInFramesRef.current = 0;
              stopPlayback();
              if (ws.readyState === WebSocket.OPEN) {
                ws.send(JSON.stringify({ type: "barge_in" }));
              }
            }
          } else {
            bargeInFramesRef.current = 0;
          }
        } else {
          bargeInFramesRef.current = 0;
        }

        if (ws.readyState === WebSocket.OPEN) {
          const pcm16 = downsampleToInt16(
            inputData,
            captureCtx.sampleRate,
            TARGET_INPUT_SAMPLE_RATE
          );
          ws.send(pcm16.buffer);
        }
      };

      source.connect(processor);
      // Connect to a zero-gain node so ScriptProcessor runs without echoing mic to speakers
      const silentGain = captureCtx.createGain();
      silentGain.gain.value = 0;
      processor.connect(silentGain);
      silentGain.connect(captureCtx.destination);
    } catch (err) {
      cleanupAudio();
      setConnectionStatus("disconnected");
      setCallState("error");
      const msg =
        err instanceof DOMException && err.name === "NotAllowedError"
          ? "Microphone permission was denied. Please allow microphone access to start the voice call."
          : err instanceof Error
          ? err.message
          : "Could not start audio session.";
      setErrorMessage(msg);
    }
  }, [caseId, cleanupAudio, enqueuePcmPlayback, onActionPlanUpdate, onCaseUpdate, onSessionReady, stopPlayback, token, upsertTranscript]);

  const toggleMute = useCallback(() => {
    setIsMuted((prev) => {
      const next = !prev;
      if (wsRef.current?.readyState === WebSocket.OPEN) {
        wsRef.current.send(JSON.stringify({ type: "mute", muted: next }));
      }
      return next;
    });
  }, []);

  const toggleSpeakerMute = useCallback(() => {
    setIsSpeakerMuted((prev) => !prev);
  }, []);

  const clearTranscripts = useCallback(() => {
    setTranscripts([]);
  }, []);

  useEffect(() => {
    return () => {
      intentionalEndRef.current = true;
      if (pingIntervalRef.current !== null) {
        window.clearInterval(pingIntervalRef.current);
      }
      wsRef.current?.close();
      cleanupAudio();
    };
  }, [cleanupAudio]);

  return {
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
  };
}
