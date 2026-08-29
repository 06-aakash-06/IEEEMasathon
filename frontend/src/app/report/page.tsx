"use client";

import { useEffect, useState } from "react";
import { getReport, reportCsvUrl, reportPdfUrl, ReportResponse } from "@/lib/api";
import { useDataset } from "@/lib/dataset-context";

function renderMarkdown(text: string) {
  // The report text is generated server-side with emoji markers; strip them for this UI.
  const lines = text.replace(/[\p{Extended_Pictographic}️]/gu, "").split("\n");
  const blocks: React.ReactNode[] = [];
  let tableRows: string[][] = [];
  let key = 0;

  const renderInline = (s: string) => {
    const parts = s.split(/(\*\*.*?\*\*)/g);
    return parts.map((p, i) =>
      p.startsWith("**") && p.endsWith("**") ? <strong key={i}>{p.slice(2, -2)}</strong> : p
    );
  };

  const flushTable = () => {
    if (tableRows.length === 0) return;
    const [header, ...body] = tableRows;
    blocks.push(
      <div key={key++} className="table-scroll" style={{ margin: "16px 0" }}>
        <table className="table">
          <thead>
            <tr>
              {header.map((h, i) => (
                <th key={i}>{renderInline(h)}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {body.map((r, i) => (
              <tr key={i}>
                {r.map((c, j) => (
                  <td key={j}>{renderInline(c)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    );
    tableRows = [];
  };

  for (const raw of lines) {
    const line = raw.trim();
    if (line.startsWith("|")) {
      const cells = line.split("|").slice(1, -1).map((c) => c.trim());
      if (!cells.every((c) => /^:?-+:?$/.test(c))) tableRows.push(cells);
      continue;
    }
    flushTable();
    if (!line) continue;
    if (line === "---") { blocks.push(<hr key={key++} className="section-rule" style={{ margin: "24px 0" }} />); continue; }
    if (line.startsWith("# ")) { blocks.push(<h2 key={key++} className="mb-2 mt-3">{renderInline(line.slice(2))}</h2>); continue; }
    if (line.startsWith("## ")) { blocks.push(<h3 key={key++} className="mb-2 mt-3">{renderInline(line.slice(3))}</h3>); continue; }
    if (line.startsWith("### ")) { blocks.push(<h3 key={key++} className="mb-1 mt-2">{renderInline(line.slice(4))}</h3>); continue; }
    if (line.startsWith("> ")) {
      blocks.push(
        <blockquote key={key++} className="mb-2" style={{ borderLeft: "2px solid var(--fg)", paddingLeft: 16, color: "var(--muted)" }}>
          {renderInline(line.slice(2).replace(/^\[!\w+\]\s*/, ""))}
        </blockquote>
      );
      continue;
    }
    if (line.startsWith("- ")) { blocks.push(<p key={key++} className="mb-1" style={{ paddingLeft: 16 }}>{renderInline(line.slice(2))}</p>); continue; }
    if (/^\d+\. /.test(line)) { blocks.push(<p key={key++} className="mb-1">{renderInline(line)}</p>); continue; }
    if (line.startsWith("*") && line.endsWith("*")) { blocks.push(<p key={key++} className="text-muted text-sm mb-1">{renderInline(line.slice(1, -1))}</p>); continue; }
    blocks.push(<p key={key++} className="mb-1">{renderInline(line)}</p>);
  }
  flushTable();
  return blocks;
}

export default function ReportPage() {
  const { datasetId } = useDataset();
  const [lowBandwidth, setLowBandwidth] = useState(false);
  const [state, setState] = useState<{ key: string; data: ReportResponse | null; error: string | null } | null>(null);

  const stateKey = `${datasetId}:${lowBandwidth}`;

  useEffect(() => {
    let active = true;
    getReport(lowBandwidth)
      .then((d) => { if (active) setState({ key: stateKey, data: d, error: null }); })
      .catch((e) => { if (active) setState({ key: stateKey, data: null, error: e.message || "Failed to load report" }); });
    return () => { active = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [stateKey]);

  const loading = !state || state.key !== stateKey;
  const data = loading ? null : state.data;
  const error = loading ? null : state.error;

  return (
    <div>
      <header className="page-header">
        <h1>Situation Report</h1>
        <p className="text-muted mt-1">Deterministic assessment summary generated from the scanned batch.</p>
      </header>

      <section className="section">
        <label className="flex items-center gap-1" style={{ cursor: "pointer" }}>
          <input type="checkbox" checked={lowBandwidth} onChange={(e) => setLowBandwidth(e.target.checked)} />
          <span>Low-bandwidth mode (SMS-style digest)</span>
        </label>
      </section>

      {loading && <div className="text-muted">Loading report…</div>}
      {error && <div className="text-accent">{error}</div>}

      {!loading && !error && data?.low_bandwidth && (
        <section className="section">
          <div className="eyebrow mb-2">Zone digests · 300 characters max</div>
          {(!data.digests || data.digests.length === 0) ? (
            <p className="text-muted">No zones available for a digest.</p>
          ) : (
            data.digests.map((d) => (
              <div key={d.zone_id} className="mb-2" style={{ maxWidth: 720 }}>
                <pre style={{ background: "var(--surface)", border: "1px solid var(--border)", padding: 16, whiteSpace: "pre-wrap", fontFamily: "var(--font-mono)", fontSize: 12 }}>
                  {d.text}
                </pre>
                <p className="text-sm text-faint mt-1">{d.text.length} characters</p>
              </div>
            ))
          )}
        </section>
      )}

      {!loading && !error && data && !data.low_bandwidth && (
        <>
          <section className="section" style={{ maxWidth: 720 }}>
            <div className="eyebrow mb-2">Executive narrative</div>
            {data.narrative ? (
              <>
                <p>{data.narrative}</p>
                {data.llm_model && (
                  <p className="text-sm text-faint mt-1">
                    Generated by {data.llm_model} from the statistics below; no figure is model-authored.
                  </p>
                )}
              </>
            ) : (
              <div className="mark">
                <p className="text-muted">Report generation unavailable.</p>
                {data.narrative_unavailable_reason && (
                  <p className="text-sm text-faint mt-1">{data.narrative_unavailable_reason}</p>
                )}
                <p className="text-sm text-faint mt-1">
                  The deterministic report below is unaffected — every figure in it is computed locally.
                </p>
              </div>
            )}
          </section>
          <section className="section" style={{ maxWidth: 840 }}>
            {renderMarkdown(data.report_text || "")}
          </section>

          <section className="section">
            <div className="flex gap-1">
              <a className="btn btn-ghost" href={reportCsvUrl()}>Download CSV</a>
              <a className="btn btn-ghost" href={reportPdfUrl()}>Download PDF</a>
            </div>
          </section>
        </>
      )}
    </div>
  );
}
