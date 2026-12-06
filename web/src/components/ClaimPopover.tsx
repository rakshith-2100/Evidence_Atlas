import type { ClaimView } from "../types";
import Modal from "./Modal";
import { IconCheck, IconExternal } from "./Icons";

/** The claims behind one citation chip: what the paper says, the exact quote, and the verifier's verdict. */
export default function ClaimPopover({ claims, onClose }: { claims: ClaimView[]; onClose: () => void }) {
  const first = claims[0];
  return (
    <Modal title={<>{first.ref ? <span className="ref">[{first.ref}]</span> : null} {first.paper}{first.year ? `, ${first.year}` : ""}</>} onClose={onClose}>
      <div className="claims">
        {claims.map((c) => (
          <div key={c.id} className="claim">
            <div className="claim-text">{c.claim}</div>
            <div className="claim-meta small">
              <span className={`verdict v-${c.verdict}`}>
                {c.verdict === "supported" ? <><IconCheck size={12} /> verified</> : c.verdict === "partial" ? "partly supported" : c.verdict}
              </span>
              {c.preprint && <span className="muted">preprint</span>}
              {c.study_type && <span className="muted">{c.study_type}</span>}
            </div>
            {Object.keys(c.fields).length > 0 && (
              <dl className="fields small">
                {Object.entries(c.fields).map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{String(v)}</dd></div>)}
              </dl>
            )}
            {c.evidence.map((e, i) => (
              <blockquote key={i} className="quote">
                <div>“{e.quote}”</div>
                {e.reading && <div className="muted small">Read off the figure (an estimate): {e.reading}</div>}
                <div className="quote-foot small muted">
                  <span>{e.where}{e.cell ? `, ${e.cell}` : ""}</span>
                  {e.checked && <span>· found word for word</span>}
                  {e.link && <a href={e.link} target="_blank" rel="noreferrer">Open in the paper <IconExternal size={12} /></a>}
                </div>
              </blockquote>
            ))}
            {c.note && c.verdict !== "supported" && <div className="muted small">Verifier: {c.note}</div>}
          </div>
        ))}
      </div>
    </Modal>
  );
}
