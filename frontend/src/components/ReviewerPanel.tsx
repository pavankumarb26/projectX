import { useCallback, useEffect, useState } from "react";
import { Check, Lock, ShieldCheck, X } from "lucide-react";
import type {
  AuthSession,
  KnowledgeChunkData,
  KnowledgeRecordData,
} from "../types/case";

interface ReviewerPanelProps {
  reviewerSession: AuthSession | null;
  onLoginSuccess: (session: AuthSession) => void;
  onLogout: () => void;
}

export function ReviewerPanel({
  reviewerSession,
  onLoginSuccess,
  onLogout,
}: ReviewerPanelProps) {
  const [reviewerId, setReviewerId] = useState("");
  const [passcode, setPasscode] = useState("");
  const [authError, setAuthError] = useState<string | null>(null);

  const [records, setRecords] = useState<KnowledgeRecordData[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [selectedRecord, setSelectedRecord] = useState<KnowledgeRecordData | null>(null);
  const [chunks, setChunks] = useState<KnowledgeChunkData[]>([]);
  const [notes, setNotes] = useState("");
  const [statusMsg, setStatusMsg] = useState<string | null>(null);

  const loadRecords = useCallback(async () => {
    if (!reviewerSession) return;
    const res = await fetch("/api/reviewer/records", {
      headers: { Authorization: `Bearer ${reviewerSession.access_token}` },
    });
    if (res.ok) {
      const data: KnowledgeRecordData[] = await res.json();
      setRecords(data);
    }
  }, [reviewerSession]);

  const loadRecordDetail = useCallback(
    async (id: string) => {
      if (!reviewerSession) return;
      setSelectedId(id);
      const res = await fetch(`/api/reviewer/records/${id}`, {
        headers: { Authorization: `Bearer ${reviewerSession.access_token}` },
      });
      if (res.ok) {
        const data = await res.json();
        setSelectedRecord(data.record);
        setChunks(data.chunks || []);
      }
    },
    [reviewerSession]
  );

  useEffect(() => {
    void loadRecords();
  }, [loadRecords]);

  const handleLogin = async (e: React.FormEvent) => {
    e.preventDefault();
    setAuthError(null);
    const res = await fetch("/api/auth/reviewer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ reviewer_id: reviewerId, passcode }),
    });
    if (!res.ok) {
      setAuthError("Invalid reviewer ID or passcode.");
      return;
    }
    const data: AuthSession = await res.json();
    onLoginSuccess(data);
  };

  const handleClaimAction = async (
    recordId: string,
    claimId: string,
    action: "approve" | "reject"
  ) => {
    if (!reviewerSession) return;
    setStatusMsg(null);
    const res = await fetch(
      `/api/reviewer/records/${recordId}/claims/${claimId}/${action}`,
      {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${reviewerSession.access_token}`,
        },
        body: JSON.stringify({ notes }),
      }
    );
    const body = await res.json();
    if (!res.ok) {
      setStatusMsg(body.detail || `Failed to ${action} claim.`);
      return;
    }
    setSelectedRecord(body.record);
    setStatusMsg(`Claim ${claimId} ${action}d successfully.`);
    await loadRecords();
  };

  if (!reviewerSession) {
    return (
      <div className="mx-auto max-w-md rounded-2xl border border-slate-800 bg-slate-900/70 p-6">
        <div className="mb-4 flex items-center gap-2 text-white">
          <Lock className="h-5 w-5 text-teal-400" />
          <h2 className="text-base font-semibold">
            Government Knowledge Reviewer Sign-In
          </h2>
        </div>
        <form onSubmit={handleLogin} className="flex flex-col gap-3">
          <input
            type="text"
            value={reviewerId}
            onChange={(e) => setReviewerId(e.target.value)}
            placeholder="Reviewer ID"
            required
            className="rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
          />
          <input
            type="password"
            value={passcode}
            onChange={(e) => setPasscode(e.target.value)}
            placeholder="Reviewer Passcode"
            required
            className="rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
          />
          {authError && <p className="text-xs text-rose-400">{authError}</p>}
          <button
            type="submit"
            className="rounded-xl bg-teal-500 px-4 py-2 text-sm font-semibold text-slate-950 hover:bg-teal-400"
          >
            Sign In as Reviewer
          </button>
        </form>
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-4">
      <div className="flex items-center justify-between rounded-xl border border-slate-800 bg-slate-900/70 px-4 py-3 text-xs">
        <span className="flex items-center gap-2 text-slate-200">
          <ShieldCheck className="h-4 w-4 text-emerald-400" />
          Signed in as reviewer: <strong>{reviewerSession.user_id}</strong>
        </span>
        <button
          onClick={onLogout}
          className="rounded-lg border border-slate-700 px-2.5 py-1 text-slate-300 hover:bg-slate-800"
        >
          Sign Out
        </button>
      </div>

      {statusMsg && (
        <div className="rounded-xl border border-teal-500/40 bg-teal-500/10 px-4 py-2 text-xs text-teal-200">
          {statusMsg}
        </div>
      )}

      <div className="grid gap-4 md:grid-cols-3">
        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
          <h3 className="mb-3 text-sm font-semibold text-white">
            Scheme Records ({records.length})
          </h3>
          {records.length === 0 ? (
            <p className="text-xs text-slate-500">No ingested knowledge records yet.</p>
          ) : (
            <ul className="space-y-2">
              {records.map((rec) => (
                <li key={rec.id}>
                  <button
                    onClick={() => void loadRecordDetail(rec.id)}
                    className={`w-full rounded-xl border p-2.5 text-left text-xs ${
                      selectedId === rec.id
                        ? "border-teal-500 bg-teal-500/10 text-white"
                        : "border-slate-800 bg-slate-950/60 text-slate-300 hover:border-slate-700"
                    }`}
                  >
                    <p className="font-semibold">{rec.scheme_or_procedure_name}</p>
                    <p className="text-[11px] text-slate-400">
                      {rec.verification_status} • v{rec.source_version}
                    </p>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>

        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4 md:col-span-2">
          {!selectedRecord ? (
            <p className="text-xs text-slate-400">
              Select a scheme record to inspect supporting chunks and approve/reject claims.
            </p>
          ) : (
            <div className="flex flex-col gap-4">
              <div>
                <h3 className="text-sm font-semibold text-white">
                  {selectedRecord.scheme_or_procedure_name}
                </h3>
                <p className="text-xs text-slate-400">
                  {selectedRecord.department} • GO: {selectedRecord.go_or_document_reference || "N/A"} •{" "}
                  <a
                    href={selectedRecord.official_source_url}
                    target="_blank"
                    rel="noreferrer"
                    className="text-teal-400 underline"
                  >
                    Official Source
                  </a>
                </p>
              </div>

              <input
                type="text"
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
                placeholder="Reviewer verification notes (optional)..."
                className="rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white"
              />

              <div className="space-y-2">
                <p className="text-xs font-semibold text-slate-300">Claims</p>
                {selectedRecord.claims.map((cl) => (
                  <div
                    key={cl.claim_id}
                    className="rounded-xl border border-slate-800 bg-slate-950/60 p-3 text-xs"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-semibold text-teal-300">
                        {cl.claim_type}: {String(cl.claim_value)}
                      </span>
                      <span className="rounded bg-slate-800 px-2 py-0.5 text-[10px] text-slate-200">
                        {cl.verification_status}
                      </span>
                    </div>
                    <p className="mt-1 text-[11px] text-slate-400">
                      Excerpt: &ldquo;{cl.supporting_excerpt}&rdquo;
                    </p>
                    <div className="mt-2 flex gap-2">
                      <button
                        onClick={() =>
                          void handleClaimAction(selectedRecord.id, cl.claim_id, "approve")
                        }
                        className="inline-flex items-center gap-1 rounded-lg bg-emerald-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-emerald-500"
                      >
                        <Check className="h-3 w-3" /> Approve
                      </button>
                      <button
                        onClick={() =>
                          void handleClaimAction(selectedRecord.id, cl.claim_id, "reject")
                        }
                        className="inline-flex items-center gap-1 rounded-lg bg-rose-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-rose-500"
                      >
                        <X className="h-3 w-3" /> Reject
                      </button>
                    </div>
                  </div>
                ))}
              </div>

              {chunks.length > 0 && (
                <div className="space-y-1.5">
                  <p className="text-xs font-semibold text-slate-300">
                    Original Document Chunks ({chunks.length})
                  </p>
                  <div className="max-h-40 space-y-2 overflow-y-auto">
                    {chunks.map((ch) => (
                      <div
                        key={ch.id}
                        className="rounded-lg border border-slate-800 bg-slate-950 p-2 text-[11px] text-slate-400"
                      >
                        {ch.content}
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
