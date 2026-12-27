import { useCallback, useEffect, useState } from "react";
import { Anchor, FolderPlus, ShieldCheck } from "lucide-react";
import { CaseDetailsPanel } from "./components/CaseDetailsPanel";
import { ReviewerPanel } from "./components/ReviewerPanel";
import { VoiceCallView } from "./components/VoiceCallView";
import type {
  AssistanceActionPlan,
  AuthSession,
  CaseStateData,
} from "./types/case";
import type { HealthInfo } from "./types/voice";

const FAMILY_SESSION_KEY = "matsya_family_session";

export function App() {
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [tab, setTab] = useState<"family" | "reviewer">("family");

  const [familySession, setFamilySession] = useState<AuthSession | null>(() => {
    try {
      const raw = localStorage.getItem(FAMILY_SESSION_KEY);
      return raw ? (JSON.parse(raw) as AuthSession) : null;
    } catch {
      return null;
    }
  });
  const [reviewerSession, setReviewerSession] = useState<AuthSession | null>(null);

  const [cases, setCases] = useState<CaseStateData[]>([]);
  const [activeCaseId, setActiveCaseId] = useState<string | null>(null);
  const [activeCase, setActiveCase] = useState<CaseStateData | null>(null);
  const [actionPlan, setActionPlan] = useState<AssistanceActionPlan | null>(null);
  const [history, setHistory] = useState<{ role: string; content: string }[]>([]);
  const [sendingText, setSendingText] = useState(false);

  useEffect(() => {
    let active = true;
    fetch("/api/health")
      .then((res) => (res.ok ? res.json() : null))
      .then((data: HealthInfo | null) => {
        if (active && data) setHealth(data);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, []);

  // Ensure family session exists on load
  useEffect(() => {
    if (familySession) return;
    fetch("/api/auth/session", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ display_name: "Fisherman Family" }),
    })
      .then((res) => (res.ok ? res.json() : null))
      .then((data: AuthSession | null) => {
        if (data) {
          setFamilySession(data);
          localStorage.setItem(FAMILY_SESSION_KEY, JSON.stringify(data));
        }
      })
      .catch(() => {});
  }, [familySession]);

  const loadCases = useCallback(async () => {
    if (!familySession) return;
    const res = await fetch("/api/cases", {
      headers: { Authorization: `Bearer ${familySession.access_token}` },
    });
    if (res.ok) {
      const list: CaseStateData[] = await res.json();
      setCases(list);
      if (!activeCaseId && list.length > 0) {
        setActiveCaseId(list[0].case_id);
      }
    }
  }, [activeCaseId, familySession]);

  useEffect(() => {
    void loadCases();
  }, [loadCases]);

  const loadCaseDetail = useCallback(
    async (caseId: string) => {
      if (!familySession) return;
      const res = await fetch(`/api/cases/${caseId}`, {
        headers: { Authorization: `Bearer ${familySession.access_token}` },
      });
      if (res.ok) {
        const data = await res.json();
        setActiveCase(data.case);
        setHistory(data.history || []);
        setActionPlan(data.action_plan ? data.action_plan.action_plan : null);
      }
    },
    [familySession]
  );

  useEffect(() => {
    if (activeCaseId) {
      void loadCaseDetail(activeCaseId);
    }
  }, [activeCaseId, loadCaseDetail]);

  const handleNewCase = async () => {
    if (!familySession) return;
    const res = await fetch("/api/cases", {
      method: "POST",
      headers: { Authorization: `Bearer ${familySession.access_token}` },
    });
    if (res.ok) {
      const created: CaseStateData = await res.json();
      setActiveCaseId(created.case_id);
      setActiveCase(created);
      setHistory([]);
      setActionPlan(null);
      await loadCases();
    }
  };

  const handleSendTextTurn = async (text: string) => {
    if (!familySession || !activeCaseId) return;
    setSendingText(true);
    try {
      const res = await fetch(`/api/cases/${activeCaseId}/turns`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${familySession.access_token}`,
        },
        body: JSON.stringify({ text }),
      });
      if (res.ok) {
        const data = await res.json();
        setActiveCase(data.case);
        if (data.action_plan?.action_plan) {
          setActionPlan(data.action_plan.action_plan);
        }
        setHistory((prev) => [
          ...prev,
          { role: "user", content: text },
          { role: "assistant", content: data.reply },
        ]);
        await loadCases();
      }
    } finally {
      setSendingText(false);
    }
  };

  return (
    <div className="min-h-screen bg-gradient-to-b from-slate-950 via-slate-900 to-slate-950 text-slate-100">
      <header className="border-b border-slate-800/80 bg-slate-950/70 backdrop-blur">
        <div className="mx-auto flex max-w-5xl items-center justify-between px-4 py-4 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-teal-500/15 text-teal-400 ring-1 ring-teal-500/30">
              <Anchor className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-base font-bold tracking-tight text-white sm:text-lg">
                Matsya Aasara AI{" "}
                <span className="font-semibold text-teal-400">• మత్స్య ఆసరా</span>
              </h1>
              <p className="text-xs text-slate-400">
                One call. One case. Coordinated assistance for fishermen&apos;s families.
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              onClick={() => setTab("family")}
              className={`rounded-lg px-3 py-1.5 text-xs font-semibold ${
                tab === "family"
                  ? "bg-teal-500 text-slate-950"
                  : "border border-slate-700 text-slate-300"
              }`}
            >
              కుటుంబ సహాయం
            </button>
            <button
              onClick={() => setTab("reviewer")}
              className={`inline-flex items-center gap-1 rounded-lg px-3 py-1.5 text-xs font-semibold ${
                tab === "reviewer"
                  ? "bg-teal-500 text-slate-950"
                  : "border border-slate-700 text-slate-300"
              }`}
            >
              <ShieldCheck className="h-3.5 w-3.5" /> Reviewer
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto flex max-w-5xl flex-col gap-6 px-4 py-6 sm:px-6">
        {tab === "reviewer" ? (
          <ReviewerPanel
            reviewerSession={reviewerSession}
            onLoginSuccess={(s) => setReviewerSession(s)}
            onLogout={() => setReviewerSession(null)}
          />
        ) : (
          <>
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-800 bg-slate-900/60 px-4 py-3">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-xs font-semibold text-slate-400">
                  మీ కేసులు ({cases.length}):
                </span>
                <select
                  value={activeCaseId || ""}
                  onChange={(e) => setActiveCaseId(e.target.value || null)}
                  className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white"
                >
                  <option value="">కొత్త కేసు (New Call)</option>
                  {cases.map((c) => (
                    <option key={c.case_id} value={c.case_id}>
                      {c.incident_category} • {c.case_id.slice(0, 8)}
                    </option>
                  ))}
                </select>
              </div>
              <button
                onClick={() => void handleNewCase()}
                className="inline-flex items-center gap-1.5 rounded-lg border border-teal-500/40 bg-teal-500/15 px-3 py-1.5 text-xs font-semibold text-teal-300 hover:bg-teal-500/25"
              >
                <FolderPlus className="h-3.5 w-3.5" /> కొత్త కేసు • New Case
              </button>
            </div>

            <VoiceCallView
              health={health}
              token={familySession?.access_token}
              caseId={activeCaseId}
              onSessionReady={(cid) => {
                setActiveCaseId(cid);
                void loadCases();
              }}
              onCaseUpdate={(updated) => {
                setActiveCase(updated);
                void loadCaseDetail(updated.case_id);
              }}
              onActionPlanUpdate={(plan) => setActionPlan(plan)}
            />

            <CaseDetailsPanel
              caseState={activeCase}
              actionPlan={actionPlan}
              history={history}
              onSendTextTurn={handleSendTextTurn}
              sendingText={sendingText}
            />
          </>
        )}
      </main>
    </div>
  );
}

export default App;
