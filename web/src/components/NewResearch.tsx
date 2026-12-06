import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import type { Toast } from "../App";
import type { Me } from "../types";
import { IconSend, Logo, Spinner } from "./Icons";

const AUDIENCES = ["curious non-specialist", "high-school student", "practitioner", "researcher in the field"];
const EXAMPLES = [
  "Does intermittent fasting improve insulin sensitivity compared with calorie restriction?",
  "How do retrieval-augmented language models reduce hallucination, and when do they fail?",
  "What is known about microplastics in drinking water and human health?",
];

interface Props {
  ready: boolean;
  defaults: Me["defaults"] | null;
  onCreated: (id: string) => void;
  onToast: (t: Toast) => void;
}

export default function NewResearch({ defaults, onCreated, onToast }: Props) {
  const [topic, setTopic] = useState("");
  const [audience, setAudience] = useState(AUDIENCES[0]);
  const [papers, setPapers] = useState<number | null>(null);
  const [fill, setFill] = useState(false);
  const [busy, setBusy] = useState(false);
  const ta = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    if (!defaults) return;
    setAudience(defaults.audience);
    setPapers(defaults.max_papers);
    setFill(defaults.fill);
  }, [defaults]);
  useEffect(() => { ta.current?.focus(); }, []);

  useEffect(() => {
    const el = ta.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 220)}px`;
  }, [topic]);

  const submit = async () => {
    const t = topic.trim();
    if (t.length < 8 || busy) return;
    setBusy(true);
    try {
      const r = await api.create({ topic: t, audience, max_papers: papers, fill });
      onCreated(r.id);
    } catch (e: any) {
      onToast({ text: e.message, kind: "error" });
      setBusy(false);
    }
  };

  const audiences = AUDIENCES.includes(audience) ? AUDIENCES : [audience, ...AUDIENCES];

  return (
    <div className="new-wrap">
      <div className="new-hero">
        <div className="new-logo"><Logo size={40} /></div>
        <h1>What do you want to understand?</h1>
        <p className="muted">
          Ask a research question. Evidence Atlas finds the papers, reads them, checks every claim against the
          source, and writes an article you can question and rewrite.
        </p>
      </div>

      <div className="composer composer-big">
        <textarea
          ref={ta}
          value={topic}
          placeholder="A research question, e.g. “Which ways of shrinking the KV cache keep LLM quality?”"
          rows={2}
          maxLength={600}
          onChange={(e) => setTopic(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); submit(); }
          }}
        />
        <div className="composer-bar">
          <div className="composer-opts">
            <label className="pill-select" title="Who the article is written for">
              <span>For</span>
              <select value={audience} onChange={(e) => setAudience(e.target.value)}>
                {audiences.map((a) => <option key={a} value={a}>{a}</option>)}
              </select>
            </label>
            <label className="pill-select" title="How many papers to read">
              <span>Papers</span>
              <select value={papers ?? ""} onChange={(e) => setPapers(e.target.value ? Number(e.target.value) : null)}>
                <option value="">auto (6–10)</option>
                {[4, 6, 8, 10, 12].map((n) => <option key={n} value={n}>{n}</option>)}
              </select>
            </label>
            <label className="pill-toggle" title="After a first draft, search again for each open gap (slower, about twice the cost)">
              <input type="checkbox" checked={fill} onChange={(e) => setFill(e.target.checked)} />
              <span>Close gaps</span>
            </label>
          </div>
          <button className="send-btn" disabled={topic.trim().length < 8 || busy} onClick={submit} title="Start research">
            {busy ? <Spinner size={16} /> : <IconSend size={18} />}
          </button>
        </div>
      </div>
      <p className="new-note muted small">
        A new research usually takes 10–25 minutes and costs about $0.30–0.60 in model calls. You can leave
        this page; it keeps running.
      </p>

      <div className="examples">
        {EXAMPLES.map((e) => (
          <button key={e} className="example" onClick={() => { setTopic(e); ta.current?.focus(); }}>{e}</button>
        ))}
      </div>
    </div>
  );
}
