import { useEffect, useRef, useState } from "react";
import { api, money } from "../api";
import { fmtDuration, useElapsed, useJob } from "../hooks";
import type { ResearchDetail, Stage } from "../types";
import type { Toast } from "../App";
import { IconAlert, IconCheck, IconChevron, IconStop, Spinner } from "./Icons";

const STAGE_HELP: Record<string, string> = {
  find: "Planning sub-questions, searching arXiv and OpenAlex, screening abstracts, following citations.",
  read: "Reading each selected paper in full and extracting claims with exact quotes.",
  verify: "A second model, from a different family, checks every claim against its quote.",
  compare: "Grouping findings by question, finding agreements, disagreements and gaps.",
  write: "Explaining key terms from the papers, planning the layout, writing the article.",
  check: "Checking every sentence, table cell and number against the claims it cites.",
};

const DEFAULT_STAGES: Stage[] = [
  { key: "find", label: "Finding papers", state: "active" },
  { key: "read", label: "Reading the papers", state: "pending" },
  { key: "verify", label: "Checking every claim", state: "pending" },
  { key: "compare", label: "Comparing the findings", state: "pending" },
  { key: "write", label: "Designing and writing", state: "pending" },
  { key: "check", label: "Checking the article", state: "pending" },
];

interface Props {
  detail: ResearchDetail;
  onEnd: () => void;
  onToast: (t: Toast) => void;
}

export default function BuildProgress({ detail, onEnd, onToast }: Props) {
  const job = detail.job;
  const running = job?.status === "running";
  const { job: live, lines } = useJob(running ? job!.id : null, () => onEnd(), 1500);
  const [showLog, setShowLog] = useState(false);
  const [working, setWorking] = useState(false);
  const logRef = useRef<HTMLPreElement>(null);
  const elapsed = useElapsed(job?.started_at, running);

  useEffect(() => {
    if (showLog && logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight;
  }, [lines, showLog]);

  const stages = live?.stages || job?.stages || DEFAULT_STAGES;
  const failed = !running && detail.status !== "building";

  const resume = async () => {
    setWorking(true);
    try {
      await api.resume(detail.id);
      onEnd();
    } catch (e: any) {
      onToast({ text: e.message, kind: "error" });
    } finally {
      setWorking(false);
    }
  };

  const stop = async () => {
    if (!job || !window.confirm("Stop this build? Finished steps are kept, and you can resume later.")) return;
    await api.stop(job.id).catch((e) => onToast({ text: e.message, kind: "error" }));
  };

  const last = lines.length ? lines[lines.length - 1] : "";

  return (
    <div className="build">
      <div className="build-card">
        <div className="build-head">
          <div>
            <div className="build-title">
              {running ? "Building the article" : failed ? (
                detail.status === "failed" ? "The build failed" : detail.status === "stopped" ? "The build was stopped" : "The build was interrupted"
              ) : "Starting…"}
            </div>
            <div className="muted small">
              {running ? `Running for ${fmtDuration(elapsed)} · usually 10–25 minutes` : job?.finished_at ? `After ${fmtDuration(Math.round((new Date(job.finished_at).getTime() - new Date(job.started_at).getTime()) / 1000))}` : ""}
              {job && !running && job.cost_usd ? ` · ${money(job.cost_usd)} spent` : ""}
            </div>
          </div>
          {running ? (
            <button className="btn btn-ghost" onClick={stop}><IconStop size={14} /> Stop</button>
          ) : failed ? (
            <button className="btn btn-primary" onClick={resume} disabled={working}>
              {working ? <Spinner /> : null} Resume
            </button>
          ) : null}
        </div>

        <div className="build-topic">
          <div className="muted small">Question</div>
          <div>{detail.topic}</div>
        </div>

        <ol className="stages">
          {stages.map((s) => {
            const state = failed && s.state === "active" ? "failed" : s.state;
            return (
              <li key={s.key} className={`stage stage-${state}`}>
                <span className="stage-mark">
                  {state === "done" ? <IconCheck size={14} /> : state === "active" ? <Spinner size={14} /> : state === "failed" ? <IconAlert size={14} /> : null}
                </span>
                <div>
                  <div className="stage-label">{s.label}</div>
                  {state === "active" || state === "failed" ? <div className="muted small">{STAGE_HELP[s.key]}</div> : null}
                </div>
              </li>
            );
          })}
        </ol>

        {(detail.error || job?.error) && failed && (
          <div className="callout callout-error">
            <IconAlert size={16} />
            <div>
              <div>{detail.error || job?.error}</div>
              <div className="muted small">Resume continues from the last finished step; nothing finished is redone.</div>
            </div>
          </div>
        )}

        {running && last && <div className="build-last muted small mono" title={last}>{last}</div>}

        {running && (
          <button className="link-btn small" onClick={() => setShowLog((v) => !v)}>
            <IconChevron size={14} up={showLog} /> {showLog ? "Hide" : "Show"} details
          </button>
        )}
        {running && showLog && <pre className="build-log mono" ref={logRef}>{lines.join("\n") || "Waiting for output…"}</pre>}
      </div>
    </div>
  );
}
