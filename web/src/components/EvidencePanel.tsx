import { money } from "../api";
import type { Brief } from "../types";
import { IconBook, IconExternal, Spinner } from "./Icons";

const STANCE_LABEL = { supports: "supports", mixed: "mixed", against: "against or no effect" } as const;

/** The opening message of the conversation: what the article rests on, with details to expand. */
export default function EvidenceSummary({ brief, onOpenArticle, articleOpen }: {
  brief: Brief | null; onOpenArticle: () => void; articleOpen: boolean;
}) {
  if (!brief) return <div className="summary"><Spinner /></div>;
  const n = brief.numbers;
  const untraced = n.traced !== null && n.items ? n.items - n.traced : 0;

  return (
    <div className="summary">
      <button className={`artifact-card ${articleOpen ? "on" : ""}`} onClick={onOpenArticle} title="Show the article">
        <span className="artifact-icon"><IconBook size={18} /></span>
        <span className="artifact-text">
          <span className="artifact-title">{brief.title}</span>
          <span className="muted small">Article · {n.papers_cited} sources · built {n.date}</span>
        </span>
      </button>

      <p className="summary-lead">
        The article rests on <b>{n.claims_cited}</b> checked claims from <b>{n.papers_cited}</b> of the{" "}
        <b>{n.papers}</b> papers read.{" "}
        {untraced === 0 ? "Every clickable item in it leads to a quoted passage." : `${untraced} of ${n.items} clickable items could not be traced to a passage.`}
      </p>

      <div className="tiles tiles-4">
        <Tile value={`${n.claims_kept}`} label={`claims kept${n.claims_extracted ? ` of ${n.claims_extracted}` : ""}`} />
        <Tile value={n.final || "–"} label="sentences supported" />
        <Tile value={n.traced !== null && n.items ? `${n.traced}/${n.items}` : "–"} label="traced to a quote" />
        <Tile value={money(n.cost_usd)} label="to build" />
      </div>

      {brief.balances.length > 0 && (
        <details className="sum-sec" open>
          <summary>What the papers say</summary>
          {brief.balances.map((b, i) => (
            <details key={i} className="balance">
              <summary>
                <span className="balance-q">{b.question}</span>
                <span className="balance-counts small">
                  {b.supports > 0 && <span className="stance s-supports">{b.supports} support</span>}
                  {b.mixed > 0 && <span className="stance s-mixed">{b.mixed} mixed</span>}
                  {b.against > 0 && <span className="stance s-against">{b.against} against</span>}
                </span>
              </summary>
              <div className="balance-body small">
                <div className="muted">Position tested (an interpretation): <i>{b.position}</i></div>
                <ul>
                  {b.stances.map((s, j) => (
                    <li key={j}>
                      <span className={`stance s-${s.stance}`}>{STANCE_LABEL[s.stance]}</span>{" "}
                      {s.ref ? <span className="ref">[{s.ref}]</span> : null} {s.paper}
                      {s.reason ? <div className="muted">{s.reason}</div> : null}
                    </li>
                  ))}
                </ul>
              </div>
            </details>
          ))}
        </details>
      )}

      <details className="sum-sec">
        <summary>Papers ({brief.papers.length})</summary>
        <ul className="papers">
          {brief.papers.map((p) => (
            <li key={p.paper_id} className={p.ref ? "" : "uncited"}>
              <span className="ref">{p.ref ? `[${p.ref}]` : "·"}</span>
              <div>
                <div className="paper-title">
                  {p.link ? <a href={p.link} target="_blank" rel="noreferrer" title={p.title}>{p.short} <IconExternal size={12} /></a> : p.short}
                </div>
                <div className="muted small">
                  {[p.authors, p.year, p.status !== "unknown" ? p.status : "", p.study_type].filter(Boolean).join(" · ")}
                </div>
                <div className="muted small">
                  {p.kept} claims kept · {p.cited ? `${p.cited} cited in the article` : "not cited in the article"}
                </div>
              </div>
            </li>
          ))}
        </ul>
      </details>

      {brief.gaps.length > 0 && (
        <details className="sum-sec">
          <summary>Not answered by these papers ({brief.gaps.length})</summary>
          <ul className="gaps small">
            {brief.gaps.map((g, i) => <li key={i}>{g.description}</li>)}
          </ul>
          <p className="muted small">Ask about a gap below; if the papers cannot answer, you will be offered a search for new ones.</p>
        </details>
      )}

      <details className="sum-sec">
        <summary>How it was checked</summary>
        <ul className="models small">
          {Object.entries(brief.models).map(([k, v]) => (
            <li key={k}><span className="muted">{k}</span><span className="mono">{v}</span></li>
          ))}
        </ul>
        <p className="muted small">
          Claims are kept only if their quote is found word for word in the paper and the verifier agrees. Sentences the
          verifier could not support were cut; they are listed at the end of the article.
        </p>
      </details>
    </div>
  );
}

function Tile({ value, label }: { value: string; label: string }) {
  return (
    <div className="tile">
      <div className="tile-value">{value}</div>
      <div className="tile-label muted small">{label}</div>
    </div>
  );
}
