import { useEffect, useRef, useState } from "react";
import { money } from "../api";
import type { ChatMessage, ChatState, ClaimView } from "../types";
import { IconBook, IconPlus, IconSearch, IconSend, IconStop, Spinner } from "./Icons";

const SUGGESTIONS = [
  "What is the strongest evidence here?",
  "Where do the papers disagree?",
  "Rewrite the article for a high-school student",
  "Make the summary shorter",
];

const INTENT_LABEL: Record<string, string> = {
  question: "Answer", deep_dive: "Deep dive", style: "Rewrite", focus: "New focus", edit: "Edit",
  add_answer: "Added to the article", undo: "Undo", other: "",
};

interface Props {
  intro: React.ReactNode;          // the evidence summary, shown as the first message
  chat: ChatState | null;
  pending: string | null;
  busy: boolean;
  lines: string[];
  onSend: (m: string) => void;
  onStop: () => void;
  onClaim: (c: ClaimView[]) => void;
  onOpenArticle: () => void;
}

/** The middle column, as in a chat app: the conversation scrolls, the composer stays at the bottom. */
export default function ChatColumn({ intro, chat, pending, busy, lines, onSend, onStop, onClaim, onOpenArticle }: Props) {
  const [text, setText] = useState("");
  const scrollRef = useRef<HTMLDivElement>(null);
  const ta = useRef<HTMLTextAreaElement>(null);
  const messages = chat?.messages ?? [];
  const first = useRef(true);

  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    // On opening, start at the top (the summary); afterwards follow the conversation.
    if (first.current) { first.current = false; if (!messages.length) return; }
    el.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
  }, [messages.length, pending, lines.length]);

  useEffect(() => {
    const el = ta.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 200)}px`;
  }, [text]);

  const send = (m: string) => {
    const t = m.trim();
    if (!t || busy) return;
    onSend(t);
    setText("");
  };

  const lastBot = [...messages].reverse().find((m) => m.role === "assistant");
  const progress = lines.length ? lines[lines.length - 1] : "Thinking…";

  return (
    <div className="chat-col">
      <div className="chat-scroll" ref={scrollRef}>
        <div className="chat-inner">
          {intro}
          {messages.map((m, i) => (
            <Message key={i} m={m} chat={chat!} onClaim={onClaim} onOpenArticle={onOpenArticle}
              actions={!busy && m === lastBot ? (
                <>
                  {m.offer && chat?.offer && (
                    <button className="chip-btn" onClick={() => send("yes")} title="Find, read and verify new papers for this question (a few minutes, about $0.06)">
                      <IconSearch size={14} /> Search for new papers
                    </button>
                  )}
                  {m.kind === "answer" && chat?.can_add && (
                    <button className="chip-btn" onClick={() => send("add that to the page")}>
                      <IconPlus size={14} /> Add to the article
                    </button>
                  )}
                </>
              ) : null} />
          ))}
          {pending && <div className="msg msg-user"><div className="bubble">{pending}</div></div>}
          {busy && (
            <div className="msg msg-bot">
              <div className="working small"><Spinner size={13} /> <span className="mono" title={progress}>{progress}</span></div>
            </div>
          )}
        </div>
      </div>

      <div className="chat-compose">
        {messages.length === 0 && !busy && (
          <div className="suggestions">
            {SUGGESTIONS.map((s) => <button key={s} className="chip-btn" onClick={() => send(s)}>{s}</button>)}
          </div>
        )}
        <div className="composer">
          <textarea
            ref={ta}
            rows={1}
            value={text}
            maxLength={2000}
            placeholder={busy ? "Working on it…" : "Ask a question, or ask for a rewrite"}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(text); } }}
          />
          {busy ? (
            <button className="send-btn" onClick={onStop} title="Stop"><IconStop size={16} /></button>
          ) : (
            <button className="send-btn" onClick={() => send(text)} disabled={!text.trim()} title="Send"><IconSend size={18} /></button>
          )}
        </div>
        <div className="compose-note muted">Answers come only from the checked claims; every sentence is verified against the papers.</div>
      </div>
    </div>
  );
}

function Message({ m, chat, onClaim, onOpenArticle, actions }: {
  m: ChatMessage; chat: ChatState; onClaim: (c: ClaimView[]) => void; onOpenArticle: () => void; actions: React.ReactNode;
}) {
  if (m.role === "user") {
    return <div className="msg msg-user"><div className="bubble">{m.text}</div></div>;
  }
  if (m.kind === "page") {
    // A change to the article: shown like an artifact card that opens it.
    return (
      <div className="msg msg-bot">
        <div className="bot-body">
          <button className="artifact-card" onClick={onOpenArticle}>
            <span className="artifact-icon"><IconBook size={18} /></span>
            <span className="artifact-text">
              <span className="artifact-title">{m.text}</span>
              <span className="muted small">
                {m.version !== undefined ? `Version ${m.version}` : "Article"}
                {m.cut ? ` · ${m.cut} sentence${m.cut > 1 ? "s" : ""} cut by the check` : ""}
                {m.cost ? ` · ${money(m.cost, 3)}` : ""}
              </span>
            </span>
          </button>
        </div>
      </div>
    );
  }
  const label = m.intent ? INTENT_LABEL[m.intent] : "";
  return (
    <div className="msg msg-bot">
      <div className="bot-body">
        {m.note && <div className="muted small">{m.note}</div>}
        {m.sentences && m.sentences.length ? (
          <p className="answer">
            {m.sentences.map((s, i) => (
              <span key={i}>
                {s.text}
                {s.chips?.map((c) => (
                  <button key={c.label} className={`cite ${c.partial ? "partial" : ""}`}
                    title={c.partial ? "Partly supported claim" : "Show the passage"}
                    onClick={() => onClaim(c.ids.map((id) => chat.claims[id]).filter(Boolean))}>
                    {c.label}
                  </button>
                ))}{" "}
              </span>
            ))}
          </p>
        ) : (
          <p className="answer">{m.text}</p>
        )}
        {m.covered === "partly" && (
          <div className="muted small">Only partly answered by these papers{m.missing ? `: missing ${m.missing}` : "."}</div>
        )}
        {m.covered === "no" && m.missing && <div className="muted small">Missing: {m.missing}</div>}
        <div className="msg-foot">
          {actions}
          <span className="muted small">{[label, m.cost ? money(m.cost, 3) : ""].filter(Boolean).join(" · ")}</span>
        </div>
      </div>
    </div>
  );
}
