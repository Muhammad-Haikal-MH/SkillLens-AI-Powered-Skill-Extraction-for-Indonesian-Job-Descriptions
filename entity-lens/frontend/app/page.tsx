"use client";

import { FormEvent, useEffect, useMemo, useState } from "react";

type Entity = { text: string; label: string; start: number; end: number };

const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/$/, "");
const jobPostingExample = "Kami sedang mencari Web Developer berpengalaman yang menguasai pemrograman PHP, framework Laravel, serta database MySQL. Anda harus mampu bekerja sama dalam tim, memiliki kemampuan komunikasi yang baik, dan terbiasa menggunakan Git untuk kolaborasi";
const examples = [
  { title: "Job posting", text: jobPostingExample },
  { title: "Skills & tech", text: "Saya memiliki kemampuan analisis data, komunikasi tim, dan pengalaman menggunakan Python." },
  { title: "Developer", text: "Budi menguasai SQL, machine learning, dan manajemen proyek." },
];
const styles: Record<string, string> = {
  PERSON: "entity-person",
  ORGANIZATION: "entity-organization",
  LOCATION: "entity-location",
  HSkill: "entity-hskill",
  SSkill: "entity-sskill",
  Tech: "entity-tech",
};
const labelNames: Record<string, string> = { HSkill: "hard skill", SSkill: "soft skill", Tech: "technology" };

export default function Home() {
  const [text, setText] = useState(jobPostingExample);
  const [entities, setEntities] = useState<Entity[] | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [entityTypes, setEntityTypes] = useState(["HSkill", "SSkill", "Tech"]);

  useEffect(() => {
    const controller = new AbortController();
    fetch(`${API_URL}/health`, { signal: controller.signal })
      .then((response) => response.json())
      .then((payload) => { if (Array.isArray(payload.labels)) setEntityTypes(payload.labels); })
      .catch(() => {});
    return () => controller.abort();
  }, []);

  async function analyze(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setError("");
    setEntities(null);
    if (!text.trim()) {
      setError("Enter some text to analyze.");
      return;
    }
    if (Array.from(text).length > 10_000) {
      setError("Text must be 10,000 characters or fewer.");
      return;
    }
    setLoading(true);
    try {
      const response = await fetch(`${API_URL}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });
      const payload = await response.json();
      if (!response.ok) {
        const detail = typeof payload.detail === "string" ? payload.detail : "Please check your input and try again.";
        throw new Error(detail);
      }
      setEntities(payload.entities as Entity[]);
    } catch (reason) {
      setError(reason instanceof Error && reason.message.includes("fetch")
        ? "Could not reach the API. Check that the backend is running."
        : reason instanceof Error ? reason.message : "Analysis failed. Please try again.");
    } finally {
      setLoading(false);
    }
  }

  function clear() {
    setText(""); setEntities(null); setError("");
  }

  const counts = useMemo(() => (entities ?? []).reduce<Record<string, number>>((all, entity) => {
    all[entity.label] = (all[entity.label] ?? 0) + 1;
    return all;
  }, {}), [entities]);

  const highlightedText = useMemo(() => {
    if (!entities) return <span className="muted-placeholder">Your analyzed text will appear here, with entities highlighted.</span>;
    if (!entities.length) return <>{text || "No text to display."}<span className="no-entities"> No entities found</span></>;
    const ordered = [...entities].sort((a, b) => a.start - b.start);
    const parts = [];
    let cursor = 0;
    const toUtf16Offset = (codePointOffset: number) => Array.from(text).slice(0, codePointOffset).join("").length;
    ordered.forEach((entity, index) => {
      const start = toUtf16Offset(entity.start);
      const end = toUtf16Offset(entity.end);
      if (start < cursor || end > text.length) return;
      if (start > cursor) parts.push(<span key={`text-${index}`}>{text.slice(cursor, start)}</span>);
      parts.push(<mark className={styles[entity.label] ?? "entity-other"} key={`entity-${index}`} title={entity.label}>{text.slice(start, end)}<span className="mark-label">{entity.label}</span></mark>);
      cursor = end;
    });
    if (cursor < text.length) parts.push(<span key="tail">{text.slice(cursor)}</span>);
    return parts;
  }, [entities, text]);

  return (
    <main className="shell">
      <header className="topbar">
        <a className="brand" href="#" aria-label="SkillLens home"><span className="brand-icon">S</span><span>Skill<span className="brand-light">Lens</span></span></a>
      </header>

      <section className="intro">
        <div className="eyebrow"><span className="eyebrow-line" /> INDONESIAN NLP · INDO-BERT</div>
        <h1>Skill Extraction <span>with IndoBERT</span></h1>
        <p>AI untuk mengekstrak hard skills, soft skills, dan teknologi dari deskripsi lowongan kerja berbahasa Indonesia.</p>
      </section>

      <section className="workspace">
        <form className="panel input-panel" onSubmit={analyze}>
          <div className="panel-heading"><div><span className="step-number">01</span><h2>Input text</h2></div><span className="input-format">PLAIN TEXT</span></div>
          <textarea value={text} onChange={(event) => { setText(event.target.value); setEntities(null); setError(""); }} placeholder="Paste or type your text here…" aria-label="Text to analyze" />
          <div className="input-meta"><span>{Array.from(text).length.toLocaleString()} / 10,000 characters</span><span>UTF-8 · English</span></div>
          <div className="examples"><span className="examples-label">TRY AN EXAMPLE</span>{examples.map((example) => <button className="example-chip" type="button" key={example.title} onClick={() => { setText(example.text); setEntities(null); setError(""); }}>{example.title}</button>)}</div>
          {error && <div className="error-message" role="alert"><span>!</span>{error}</div>}
          <div className="form-actions"><button className="clear-button" type="button" onClick={clear}>Clear</button><button className="analyze-button" type="submit" disabled={loading}>{loading ? <><span className="spinner" />Analyzing…</> : <>Analyze text <span aria-hidden="true">↗</span></>}</button></div>
        </form>

        <section className="panel result-panel" aria-live="polite">
          <div className="panel-heading"><div><span className="step-number">02</span><h2>Recognized entities</h2></div><span className={`result-state ${entities ? "complete" : ""}`}>{entities ? "ANALYSIS COMPLETE" : "AWAITING INPUT"}</span></div>
          <div className="summary-row"><div className="summary-total"><strong>{entities?.length ?? "—"}</strong><span>entities found</span></div><div className="type-summary">{entityTypes.map((label) => <div className="type-stat" key={label}><i className={`legend-dot ${styles[label] ?? "entity-other"}`} /><span>{labelNames[label] ?? label}</span><b>{entities ? counts[label] ?? 0 : "—"}</b></div>)}</div></div>
          <div className="highlight-box"><div className="highlight-header"><span>HIGHLIGHTED TEXT</span><span className="highlight-help">Hover a highlight to see its type</span></div><p className="highlight-content">{highlightedText}</p></div>
          <div className="entity-table-wrap"><div className="table-heading"><span>ENTITY DETAILS</span><span>{entities?.length ?? 0} ROWS</span></div><table><thead><tr><th>ENTITY</th><th>TYPE</th><th>POSITION</th></tr></thead><tbody>{entities?.length ? entities.map((entity, index) => <tr key={`${entity.start}-${entity.end}-${index}`}><td><span className="entity-name">{entity.text}</span></td><td><span className={`type-badge ${styles[entity.label] ?? "entity-other"}`}>{entity.label}</span></td><td className="position-cell">{entity.start}–{entity.end}</td></tr>) : <tr><td colSpan={3} className="empty-table">{entities ? "No entities found in this text." : "Results will appear after analysis."}</td></tr>}</tbody></table></div>
        </section>
      </section>

      <section className="project-info panel" aria-labelledby="project-title">
        <div className="project-overview">
          <div className="eyebrow"><span className="eyebrow-line" /> TENTANG PROYEK</div>
          <h2 id="project-title">AI-powered skill extraction untuk lowongan kerja Indonesia</h2>
          <p>SkillLens menggunakan model IndoBERT NER yang di-fine-tune untuk menemukan kebutuhan keterampilan dari teks lowongan kerja dan mengelompokkannya menjadi kategori yang mudah dianalisis.</p>
          <div className="skill-tags"><span>Hard Skills</span><span>Soft Skills</span><span>Technologies</span></div>
        </div>

        <div className="project-facts">
          <div><span>BASE MODEL</span><strong>indobenchmark/indobert-base-p1</strong></div>
          <div><span>DATASET</span><strong>NERSkill.Id</strong></div>
          <div><span>DATA SETELAH CLEANING</span><strong>3.867 dari 4.301 sequence</strong></div>
          <div><span>NER LABELS</span><strong>7 tag BIO · O, B/I-HSkill, B/I-SSkill, B/I-Tech</strong></div>
        </div>

        <div className="evaluation">
          <div className="evaluation-heading"><div><span className="eyebrow"><span className="eyebrow-line" /> HASIL VALIDASI</span><h3>Metrik entity-level</h3></div><span className="validation-tag">VALIDATION SET</span></div>
          <div className="metric-table-wrap"><table className="metric-table"><thead><tr><th>MODEL</th><th>PRECISION</th><th>RECALL</th><th>F1</th></tr></thead><tbody>
            <tr><td>IndoBERT Baseline</td><td>76,47%</td><td>76,98%</td><td>76,72%</td></tr>
            <tr className="selected-model"><td>IndoBERT + Label Smoothing</td><td>75,87%</td><td>77,97%</td><td><strong>76,91%</strong></td></tr>
          </tbody></table></div>
          <p className="metric-note"><strong>76,91% adalah F1, bukan akurasi.</strong> Metrik akurasi terpisah belum tersedia. Evaluasi final pada test set masih pending.</p>
        </div>

        <div className="methodology"><span>METODOLOGI</span><p>Data cleaning <b>→</b> group-aware split <b>→</b> selective chunking <b>→</b> WordPiece tokenization <b>→</b> BIO label alignment <b>→</b> IndoBERT fine-tuning <b>→</b> entity-level evaluation</p></div>
      </section>

      <footer><span>SkillLens <span className="footer-muted">· Ekstraksi skill berbahasa Indonesia dengan IndoBERT</span></span><a href="https://github.com" target="_blank" rel="noreferrer">GitHub <span aria-hidden="true">↗</span></a></footer>
    </main>
  );
}
