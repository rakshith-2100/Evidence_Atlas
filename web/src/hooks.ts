import { useEffect, useRef, useState } from "react";
import { api } from "./api";
import type { JobPoll } from "./types";

/** The selected research item lives in the URL (/r/<id>), so a reload or a shared link keeps it. */
export function useRoute(): [string | null, (id: string | null) => void] {
  const parse = () => {
    const m = window.location.pathname.match(/^\/r\/([\w-]+)/);
    return m ? m[1] : null;
  };
  const [id, setId] = useState<string | null>(parse);
  useEffect(() => {
    const on = () => setId(parse());
    window.addEventListener("popstate", on);
    return () => window.removeEventListener("popstate", on);
  }, []);
  const go = (next: string | null) => {
    const path = next ? `/r/${next}` : "/";
    if (window.location.pathname !== path) window.history.pushState(null, "", path);
    setId(next);
  };
  return [id, go];
}

/** Follows a running job: its progress lines accumulate; onEnd fires once when it finishes. */
export function useJob(jobId: string | null, onEnd: (job: JobPoll) => void, interval = 1000) {
  const [job, setJob] = useState<JobPoll | null>(null);
  const [lines, setLines] = useState<string[]>([]);
  const endRef = useRef(onEnd);
  endRef.current = onEnd;

  useEffect(() => {
    setJob(null);
    setLines([]);
    if (!jobId) return;
    let after = 0;
    let alive = true;
    let timer: number | undefined;
    const tick = async () => {
      try {
        const j = await api.job(jobId, after);
        if (!alive) return;
        if (j.events.length) {
          after = j.events[j.events.length - 1].id;
          setLines((prev) => [...prev, ...j.events.map((e) => e.line)].slice(-400));
        }
        setJob(j);
        if (j.status !== "running") {
          endRef.current(j);
          return;
        }
      } catch { /* the server may be restarting; try again */ }
      if (alive) timer = window.setTimeout(tick, interval);
    };
    tick();
    return () => {
      alive = false;
      window.clearTimeout(timer);
    };
  }, [jobId, interval]);

  return { job, lines };
}

export function useInterval(fn: () => void, ms: number | null) {
  const ref = useRef(fn);
  ref.current = fn;
  useEffect(() => {
    if (ms === null) return;
    const t = window.setInterval(() => ref.current(), ms);
    return () => window.clearInterval(t);
  }, [ms]);
}

/** Seconds since an ISO time, updated every second while `running`. */
export function useElapsed(since: string | null | undefined, running: boolean): number {
  const [now, setNow] = useState(Date.now());
  useInterval(() => setNow(Date.now()), running ? 1000 : null);
  if (!since) return 0;
  return Math.max(0, Math.floor((now - new Date(since).getTime()) / 1000));
}

export function fmtDuration(s: number): string {
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  return m < 60 ? `${m} min ${s % 60}s` : `${Math.floor(m / 60)} h ${m % 60} min`;
}
