import { useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  ClipboardList,
  FileText,
  Send,
  ShieldAlert,
} from "lucide-react";
import type { AssistanceActionPlan, CaseStateData } from "../types/case";

interface CaseDetailsPanelProps {
  caseState: CaseStateData | null;
  actionPlan: AssistanceActionPlan | null;
  history: { role: string; content: string }[];
  onSendTextTurn: (text: string) => Promise<void>;
  sendingText: boolean;
}

export function CaseDetailsPanel({
  caseState,
  actionPlan,
  history,
  onSendTextTurn,
  sendingText,
}: CaseDetailsPanelProps) {
  const [inputText, setInputText] = useState("");

  if (!caseState) {
    return (
      <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5 text-sm text-slate-400">
        కేసు వివరాలు చూడటానికి కొత్త కేసు ప్రారంభించండి లేదా పాత కేసును ఎంచుకోండి.
      </div>
    );
  }

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = inputText.trim();
    if (!trimmed || sendingText) return;
    setInputText("");
    await onSendTextTurn(trimmed);
  };

  return (
    <div className="flex flex-col gap-5">
      {/* Text Follow-up Conversation */}
      <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
        <h3 className="mb-3 text-sm font-semibold text-white">
          టెక్స్ట్ ద్వారా అడగండి • Follow-up Message
        </h3>
        {history.length > 0 && (
          <div className="mb-3 flex max-h-56 flex-col gap-2 overflow-y-auto pr-1">
            {history.map((turn, idx) => (
              <div
                key={idx}
                className={`rounded-xl px-3 py-2 text-sm ${
                  turn.role === "user"
                    ? "self-end bg-teal-600/25 text-teal-100"
                    : "self-start bg-slate-800 text-slate-200"
                }`}
              >
                <span className="mr-1.5 text-[11px] font-semibold uppercase text-slate-400">
                  {turn.role === "user" ? "మీరు:" : "సహాయం:"}
                </span>
                {turn.content}
              </div>
            ))}
          </div>
        )}
        <form onSubmit={handleSubmit} className="flex gap-2">
          <input
            type="text"
            value={inputText}
            onChange={(e) => setInputText(e.target.value)}
            placeholder="తెలుగు లేదా Tenglish లో మీ ప్రశ్న రాయండి..."
            className="flex-1 rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white placeholder-slate-500 focus:border-teal-500 focus:outline-none"
          />
          <button
            type="submit"
            disabled={sendingText || !inputText.trim()}
            className="inline-flex items-center gap-1.5 rounded-xl bg-teal-500 px-4 py-2 text-sm font-semibold text-slate-950 hover:bg-teal-400 disabled:opacity-50"
          >
            <Send className="h-4 w-4" />
            {sendingText ? "పంపుతోంది..." : "పంపండి"}
          </button>
        </form>
      </div>

      {/* Case Status & Facts */}
      <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <ClipboardList className="h-4 w-4 text-teal-400" />
            <h3 className="text-sm font-semibold text-white">
              కేసు వివరాలు • Case Status
            </h3>
          </div>
          <div className="flex flex-wrap gap-2 text-xs">
            <span className="rounded-full border border-slate-700 bg-slate-800 px-2.5 py-0.5 text-slate-200">
              {caseState.incident_category}
            </span>
            <span
              className={`rounded-full border px-2.5 py-0.5 font-medium ${
                caseState.urgency === "emergency"
                  ? "border-rose-500/40 bg-rose-500/15 text-rose-300"
                  : "border-sky-500/40 bg-sky-500/15 text-sky-300"
              }`}
            >
              {caseState.urgency}
            </span>
            <span className="rounded-full border border-slate-700 bg-slate-800 px-2.5 py-0.5 text-slate-300">
              {caseState.case_status}
            </span>
          </div>
        </div>

        <div className="grid gap-3 sm:grid-cols-2">
          <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3">
            <p className="mb-2 text-xs font-semibold text-slate-400">
              తెలిసిన వివరాలు (Collected Facts)
            </p>
            {Object.keys(caseState.known_facts).length === 0 ? (
              <p className="text-xs text-slate-500">ఇంకా వివరాలు నమోదు కాలేదు.</p>
            ) : (
              <ul className="space-y-1.5 text-xs">
                {Object.values(caseState.known_facts).map((f) => (
                  <li key={f.field_name} className="flex items-center justify-between gap-2">
                    <span className="text-slate-300">
                      {f.field_name}: <strong>{String(f.value)}</strong>
                    </span>
                    <span
                      className={`rounded px-1.5 py-0.5 text-[10px] ${
                        f.source === "officially_verified"
                          ? "bg-emerald-500/15 text-emerald-300"
                          : "bg-amber-500/15 text-amber-300"
                      }`}
                    >
                      {f.source === "officially_verified"
                        ? "Verified"
                        : "Family Reported"}
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </div>

          <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-3">
            <p className="mb-2 text-xs font-semibold text-slate-400">
              ఇంకా కావాల్సిన వివరాలు (Missing / Conflicts)
            </p>
            {caseState.missing_information.length === 0 &&
            caseState.conflicting_information.filter((c) => !c.resolved).length === 0 ? (
              <p className="text-xs text-emerald-400">ప్రధాన వివరాలు అన్నీ సేకరించబడ్డాయి.</p>
            ) : (
              <ul className="space-y-1 text-xs text-amber-200">
                {caseState.missing_information.map((m) => (
                  <li key={m}>• Missing: {m}</li>
                ))}
                {caseState.conflicting_information
                  .filter((c) => !c.resolved)
                  .map((c, idx) => (
                    <li key={idx} className="text-rose-300">
                      • Conflict on {c.field_name}: {String(c.previous_value)} vs{" "}
                      {String(c.new_value)}
                    </li>
                  ))}
              </ul>
            )}
          </div>
        </div>
      </div>

      {/* Personalized Action Plan & Document Checklist */}
      {actionPlan && (
        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="mb-3 flex items-center gap-2">
            <FileText className="h-4 w-4 text-teal-400" />
            <h3 className="text-sm font-semibold text-white">
              సహాయ ప్రణాళిక & పత్రాలు • Assistance Action Plan
            </h3>
          </div>

          {actionPlan.human_verification_requirements.length > 0 && (
            <div className="mb-4 rounded-xl border border-amber-500/40 bg-amber-500/10 p-3 text-xs text-amber-200">
              <div className="mb-1 flex items-center gap-1.5 font-semibold">
                <ShieldAlert className="h-4 w-4 text-amber-400" />
                అధికారిక నిర్ధారణ అవసరం • Human Verification Needed
              </div>
              <ul className="space-y-1">
                {actionPlan.human_verification_requirements.map((req, idx) => (
                  <li key={idx}>• {req}</li>
                ))}
              </ul>
            </div>
          )}

          {actionPlan.next_recommended_action && (
            <div className="mb-4 rounded-xl border border-teal-500/30 bg-teal-500/10 p-3 text-xs text-teal-100">
              <span className="font-semibold">తదుపరి అడుగు (Next Step): </span>
              {actionPlan.next_recommended_action}
            </div>
          )}

          {actionPlan.applicable_schemes.length > 0 && (
            <div className="mb-4 space-y-2">
              <p className="text-xs font-semibold text-slate-400">
                పథకాల విశ్లేషణ (Scheme Eligibility)
              </p>
              {actionPlan.applicable_schemes.map((sc, idx) => (
                <div
                  key={idx}
                  className="rounded-xl border border-slate-800 bg-slate-950/60 p-3 text-xs"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-semibold text-white">
                      {sc.scheme_or_procedure_name}
                    </span>
                    <span className="rounded bg-slate-800 px-2 py-0.5 text-slate-200">
                      {sc.eligibility_status}
                    </span>
                  </div>
                  <p className="mt-1 text-slate-400">{sc.explanation}</p>
                </div>
              ))}
            </div>
          )}

          {actionPlan.verified_document_checklist.length > 0 && (
            <div className="space-y-2">
              <p className="text-xs font-semibold text-slate-400">
                కావాల్సిన Documents (Document Checklist)
              </p>
              {actionPlan.verified_document_checklist.map((chk, idx) => (
                <div
                  key={idx}
                  className="rounded-xl border border-slate-800 bg-slate-950/60 p-3 text-xs"
                >
                  {chk.items.length === 0 ? (
                    <p className="text-slate-400">{chk.note}</p>
                  ) : (
                    <ul className="space-y-2">
                      {chk.items.map((item, i) => (
                        <li
                          key={i}
                          className="flex flex-col gap-0.5 border-b border-slate-800/70 pb-1.5 last:border-none last:pb-0"
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="flex items-center gap-1.5 font-medium text-slate-100">
                              {item.evidence_status === "VERIFIED" ? (
                                <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                              ) : (
                                <AlertCircle className="h-3.5 w-3.5 text-amber-400" />
                              )}
                              {item.document_name}
                            </span>
                            <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-300">
                              {item.evidence_status} • {item.family_status}
                            </span>
                          </div>
                          {item.purpose_explanation && (
                            <span className="text-[11px] text-slate-400">
                              {item.purpose_explanation}
                            </span>
                          )}
                        </li>
                      ))}
                    </ul>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
