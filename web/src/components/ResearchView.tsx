import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiError, pageUrl } from "../api";
import { useInterval, useJob } from "../hooks";
import type { Brief, ChatState, ClaimView, JobPoll, ResearchDetail } from "../types";
import type { Toast } from "../App";
import BuildProgress from "./BuildProgress";
import ChatColumn from "./ChatColumn";
import ClaimPopover from "./ClaimPopover";
import EvidenceSummary from "./EvidencePanel";
import { IconBook, IconClose, IconExternal, Spinner } from "./Icons";

interface Props {
  id: string;
  onChanged: () => void;
  onToast: (t: Toast) => void;
  onMissing: () => void;
}

const narrow = () => window.innerWidth < 1000;

/** Like Claude with an artifact: the conversation in the middle, the article on the far right. */
export default function ResearchView({ id, onChanged, onToast, onMissing }: Props) {
  const [detail, setDetail] = useState<ResearchDetail | null>(null);
  const [brief, setBrief] = useState<Brief | null>(null);
  const [chat, setChat] = useState<ChatState | null>(null);
  const [chatJob, setChatJob] = useState<string | null>(null);
  const [pending, setPending] = useState<string | null>(null);
  const [bust, setBust] = useState(() => Date.now());
  const [paneOpen, setPaneOpen] = useState(() => !narrow() && localStorage.getItem("atlas.pane") !== "0");
  const [frac, setFrac] = useState(() => Number(localStorage.getItem("atlas.paneFrac")) || 0.56);
  const [claim, setClaim] = useState<ClaimView[] | null>(null);
  const [pageLoading, setPageLoading] = useState(true);
  const mainRef = useRef<HTMLDivElement>(null);

  useEffect(() => { if (!narrow()) localStorage.setItem("atlas.pane", paneOpen ? "1" : "0"); }, [paneOpen]);
  useEffect(() => { localStorage.setItem("atlas.paneFrac", frac.toFixed(3)); }, [frac]);

  const loadDetail = useCallback(async () => {
    try {
      setDetail(await api.get(id));
    } catch (e) {
      if (e instanceof ApiError && e.status === 404) onMissing();
    }
  }, [id, onMissing]);

  const loadPageData = useCallback(async () => {
    const [b, c] = await Promise.allSettled([api.brief(id), api.chat(id)]);
    if (b.status === "fulfilled") setBrief(b.value);
    if (c.status === "fulfilled") {
      setChat(c.value);
      if (c.value.job && c.value.job.status === "running") {
        setChatJob(c.value.job.id);
        setPending(c.value.job.kind === "chat" ? c.value.job.message : null);
      }
    }
  }, [id]);

  useEffect(() => { loadDetail(); }, [loadDetail]);
  const ready = !!detail?.has_page && detail.status === "ready";
  useEffect(() => { if (ready) loadPageData(); }, [ready, loadPageData]);
  useInterval(loadDetail, detail && detail.status === "building" ? 3000 : null);

  const onChatEnd = useCallback(async (j: JobPoll) => {
    setChatJob(null);
    setPending(null);
    if (j.status === "failed") onToast({ text: j.error || "The request failed.", kind: "error" });
    if (j.status === "stopped") onToast({ text: "Stopped." });
    await loadPageData();
    if (j.result?.kind === "page" || j.kind === "restore") {
      setPageLoading(true);
      setBust(Date.now());
      setPaneOpen(true);  // show the changed article
    }
    onChanged();
  }, [loadPageData, onChanged, onToast]);

  const { lines: chatLines } = useJob(chatJob, onChatEnd);

  const send = async (message: string) => {
    try {
      const r = await api.send(id, message);
      setPending(message);
      setChatJob(r.job);
      onChanged();
    } catch (e: any) {
      onToast({ text: e.message, kind: "error" });
    }
  };

  const restore = async (n: number) => {
    try {
      const r = await api.restore(id, n);
      setPending(null);
      setChatJob(r.job);
    } catch (e: any) {
      onToast({ text: e.message, kind: "error" });
    }
  };

  const stop = async () => {
    if (chatJob) await api.stop(chatJob).catch(() => {});
  };

  // Drag the divider: the article pane takes the share of the width right of the pointer.
  const startDrag = (e: React.PointerEvent) => {
    e.preventDefault();
    const box = mainRef.current?.getBoundingClientRect();
    if (!box) return;
    const move = (ev: PointerEvent) => {
      const f = (box.right - ev.clientX) / box.width;
      setFrac(Math.max(0.3, Math.min(0.75, f)));
    };
    const up = () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
      document.body.classList.remove("dragging");
    };
    document.body.classList.add("dragging");
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
  };

  if (!detail) return <div className="center-fill"><Spinner size={22} /></div>;

  const title = brief?.title || detail.title;
  const head = (
    <header className="rv-head">
      <div className="rv-title-wrap">
        <h2 className="rv-title" title={detail.topic}>{title}</h2>
        <div className="rv-sub muted small">For a {brief?.audience || detail.audience}</div>
      </div>
      {ready && !paneOpen && (
        <button className="btn btn-ghost btn-sm" onClick={() => setPaneOpen(true)} title="Show the article">
          <IconBook size={15} /> Article
        </button>
      )}
    </header>
  );

  if (!ready) {
    return (
      <div className="rv">
        <section className="rv-chat">
          {head}
          <BuildProgress detail={detail} onEnd={() => { loadDetail(); onChanged(); }} onToast={onToast} />
        </section>
      </div>
    );
  }

  const versions = chat?.versions ?? [];
  const busy = !!chatJob;
  const cols = paneOpen && !narrow() ? `minmax(340px, 1fr) 6px ${Math.round(frac * 100)}%` : "minmax(0, 1fr)";

  return (
    <div className="rv">
      <div className="rv-main" ref={mainRef} style={{ gridTemplateColumns: cols }}>
        <section className="rv-chat">
          {head}
          <ChatColumn
            intro={<EvidenceSummary brief={brief} articleOpen={paneOpen} onOpenArticle={() => setPaneOpen(true)} />}
            chat={chat}
            pending={pending}
            busy={busy}
            lines={chatLines}
            onSend={send}
            onStop={stop}
            onClaim={setClaim}
            onOpenArticle={() => setPaneOpen(true)}
          />
        </section>

        {paneOpen && (
          <>
            <div className="splitter" onPointerDown={startDrag} role="separator" aria-orientation="vertical" title="Drag to resize" />
            <section className="pane" aria-label="Article">
              <div className="pane-head">
                <div className="pane-title" title={title}>{title}</div>
                {versions.length > 1 && (
                  <label className="pill-select" title="Every change makes a version; pick one to go back to it">
                    <span>v</span>
                    <select value={chat?.version ?? 0} disabled={busy} onChange={(e) => restore(Number(e.target.value))}>
                      {[...versions].reverse().map((v) => (
                        <option key={v.n} value={v.n}>{v.n} · {v.label.length > 44 ? v.label.slice(0, 43) + "…" : v.label}</option>
                      ))}
                    </select>
                  </label>
                )}
                <a className="icon-btn" href={pageUrl(id, bust)} target="_blank" rel="noreferrer" title="Open the article in a new tab (shareable HTML)">
                  <IconExternal size={17} />
                </a>
                <button className="icon-btn" onClick={() => setPaneOpen(false)} title="Close the article"><IconClose size={17} /></button>
              </div>
              <div className="pane-body">
                {pageLoading && <div className="article-loading"><Spinner size={20} /></div>}
                <iframe key={bust} className="article-frame" title="Article" src={pageUrl(id, bust)} onLoad={() => setPageLoading(false)} />
              </div>
            </section>
          </>
        )}
      </div>

      {claim && claim.length > 0 && <ClaimPopover claims={claim} onClose={() => setClaim(null)} />}
    </div>
  );
}
