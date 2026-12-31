import { useRef, useState } from "react";
import {
  AlertTriangle,
  CalendarClock,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  FileText,
  Info,
  Loader2,
  Send,
  Sparkles,
  Trash2,
  Upload,
} from "lucide-react";
import { askFollowup, explainNotice, extractFile } from "./api";
import type {
  ChatTurn,
  LanguageOption,
  LengthOption,
  LevelOption,
  NoticeResult,
} from "./types";

const CHAT_EXAMPLES = [
  "Explain this notice line by line.",
  "What are the most important things I need to know?",
  "What should I do next, and by when?",
];

const URGENCY_LABELS: Record<NoticeResult["urgency"], string> = {
  low: "LOW",
  medium: "MEDIUM",
  high: "HIGH",
};

export default function App() {
  const fileInputRef = useRef<HTMLInputElement>(null);

  // Upload state
  const [uploadOpen, setUploadOpen] = useState(true);
  const [isDragging, setIsDragging] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [imagePreviewUrl, setImagePreviewUrl] = useState<string | null>(null);
  const [extracting, setExtracting] = useState(false);
  const [extractStatus, setExtractStatus] = useState<{
    type: "info" | "error";
    text: string;
  } | null>(null);

  // Notice & options state
  const [noticeText, setNoticeText] = useState("");
  const [language, setLanguage] = useState<LanguageOption>("English");
  const [level, setLevel] = useState<LevelOption>("Simple");
  const [length, setLength] = useState<LengthOption>("Short");

  // Explanation state
  const [explaining, setExplaining] = useState(false);
  const [explainError, setExplainError] = useState<string | null>(null);
  const [explainedNotice, setExplainedNotice] = useState("");
  const [result, setResult] = useState<NoticeResult | null>(null);

  // Follow-up chat state
  const [chatHistory, setChatHistory] = useState<ChatTurn[]>([]);
  const [chatInput, setChatInput] = useState("");
  const [chatLoading, setChatLoading] = useState(false);

  function handleSelectFile(file: File | null) {
    if (imagePreviewUrl) {
      URL.revokeObjectURL(imagePreviewUrl);
    }
    setExtractStatus(null);
    setSelectedFile(file);
    if (file && file.type.startsWith("image/")) {
      setImagePreviewUrl(URL.createObjectURL(file));
    } else {
      setImagePreviewUrl(null);
    }
  }

  async function handleExtract() {
    if (!selectedFile) {
      setExtractStatus({
        type: "error",
        text: "Upload an image or PDF first.",
      });
      return;
    }
    setExtracting(true);
    setExtractStatus(null);
    try {
      const out = await extractFile(selectedFile);
      if (!out.ok) {
        setExtractStatus({
          type: "error",
          text: out.error || "Could not extract text from this file.",
        });
        return;
      }
      setNoticeText(out.text);
      setExtractStatus({
        type: "info",
        text: "Text extracted. Check it and fix any mistakes before pressing Explain.",
      });
    } catch {
      setExtractStatus({
        type: "error",
        text: "Network error while extracting text. Is the backend server running?",
      });
    } finally {
      setExtracting(false);
    }
  }

  async function handleExplain() {
    setExplaining(true);
    setExplainError(null);
    try {
      const out = await explainNotice({
        notice: noticeText,
        language,
        level,
        length,
      });
      if (!out.ok || !out.result) {
        setExplainError(out.error || "Could not explain this notice.");
        setResult(null);
        setExplainedNotice("");
        return;
      }
      setResult(out.result);
      setExplainedNotice(noticeText.trim());
    } catch {
      setExplainError(
        "Network error while explaining. Make sure the backend server is running."
      );
    } finally {
      setExplaining(false);
    }
  }

  async function handleSendChat(questionText?: string) {
    const message = (questionText ?? chatInput).trim();
    if (!message || chatLoading) return;

    const historySnapshot = chatHistory;
    setChatInput("");
    setChatHistory((prev) => [...prev, { role: "user", content: message }]);
    setChatLoading(true);

    try {
      const { answer } = await askFollowup({
        message,
        history: historySnapshot,
        notice: explainedNotice,
        result,
        language,
        level,
      });
      setChatHistory((prev) => [
        ...prev,
        { role: "assistant", content: answer },
      ]);
    } catch {
      setChatHistory((prev) => [
        ...prev,
        {
          role: "assistant",
          content: "Network error. Make sure the backend server is running.",
        },
      ]);
    } finally {
      setChatLoading(false);
    }
  }

  return (
    <div className="page-wrap">
      <main className="workspace-shell">
        <header className="hero">
          <p className="hero-kicker">Nepali · English · Made clear</p>
          <h1>Notice Saathi</h1>
          <p>
            Understand official notices without the jargon. Get a plain-language
            summary, clear next steps, and the deadlines that matter.
          </p>
        </header>

        {/* Step 1: File upload accordion */}
        <section className="upload-accordion">
          <button
            type="button"
            className="accordion-trigger"
            onClick={() => setUploadOpen((prev) => !prev)}
            aria-expanded={uploadOpen}
          >
            <span>1. Add your notice (Image or PDF)</span>
            {uploadOpen ? <ChevronUp size={18} /> : <ChevronDown size={18} />}
          </button>

          {uploadOpen && (
            <div className="accordion-body">
              <p className="section-hint">
                Choose an image or PDF under 10 MB. Scanned PDFs can be
                transcribed up to 10 pages. Review the extracted text before
                explaining it.
              </p>

              <div
                className={`dropzone ${isDragging ? "dragging" : ""}`}
                onClick={() => fileInputRef.current?.click()}
                onDragOver={(e) => {
                  e.preventDefault();
                  setIsDragging(true);
                }}
                onDragLeave={() => setIsDragging(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setIsDragging(false);
                  const dropped = e.dataTransfer.files?.[0] ?? null;
                  if (dropped) handleSelectFile(dropped);
                }}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    fileInputRef.current?.click();
                  }
                }}
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/*,.pdf"
                  onChange={(e) =>
                    handleSelectFile(e.target.files?.[0] ?? null)
                  }
                />
                <Upload size={24} />
                <span className="dropzone-title">
                  Click to choose or drag and drop an image or PDF
                </span>
                <span className="dropzone-sub">
                  Supports PNG, JPG, WEBP, and PDF (max 10 MB)
                </span>
              </div>

              {selectedFile && (
                <div className="file-preview-bar">
                  <div className="file-preview-meta">
                    <FileText size={18} />
                    <span>{selectedFile.name}</span>
                  </div>
                  <button
                    type="button"
                    className="btn-ghost"
                    onClick={() => {
                      handleSelectFile(null);
                      if (fileInputRef.current) fileInputRef.current.value = "";
                    }}
                  >
                    <Trash2 size={15} />
                    Remove
                  </button>
                </div>
              )}

              {imagePreviewUrl && (
                <div className="image-preview-wrap">
                  <img src={imagePreviewUrl} alt="Uploaded notice preview" />
                </div>
              )}

              <div className="upload-actions">
                <button
                  type="button"
                  className="btn-secondary"
                  onClick={handleExtract}
                  disabled={extracting}
                >
                  {extracting ? (
                    <>
                      <Loader2 size={16} className="spin" />
                      Extracting text...
                    </>
                  ) : (
                    "Extract text"
                  )}
                </button>
              </div>

              {extractStatus && (
                <div
                  className={`banner ${
                    extractStatus.type === "error"
                      ? "banner-error"
                      : "banner-info"
                  }`}
                >
                  {extractStatus.type === "error" ? (
                    <AlertTriangle size={18} style={{ flexShrink: 0 }} />
                  ) : (
                    <Info size={18} style={{ flexShrink: 0 }} />
                  )}
                  <span>{extractStatus.text}</span>
                </div>
              )}
            </div>
          )}
        </section>

        {/* Notice textarea */}
        <section>
          <label htmlFor="notice-input" className="field-label">
            Notice text
          </label>
          <textarea
            id="notice-input"
            className="notice-textarea"
            value={noticeText}
            onChange={(e) => setNoticeText(e.target.value)}
            placeholder="Paste a notice, bill, or circular here (Nepali, English, or mixed)..."
          />
        </section>

        {/* Options */}
        <section>
          <h2 className="section-heading">Choose how to explain it</h2>
          <p className="section-hint" style={{ marginBottom: 12 }}>
            Pick a language and level of detail, then get a clear summary and
            next steps.
          </p>

          <div className="options-grid">
            <div className="option-card">
              <label htmlFor="language-select" className="field-label">
                Output language
              </label>
              <select
                id="language-select"
                className="select-input"
                value={language}
                onChange={(e) => setLanguage(e.target.value as LanguageOption)}
              >
                <option value="English">English</option>
                <option value="Simple Nepali">Simple Nepali</option>
              </select>
            </div>

            <div className="option-card">
              <span className="field-label">Reading level</span>
              <div className="segmented-group">
                {(["Simple", "Normal"] as LevelOption[]).map((opt) => (
                  <button
                    key={opt}
                    type="button"
                    className={`segmented-btn ${level === opt ? "active" : ""}`}
                    onClick={() => setLevel(opt)}
                  >
                    {opt}
                  </button>
                ))}
              </div>
            </div>

            <div className="option-card">
              <span className="field-label">Length</span>
              <div className="segmented-group">
                {(["Short", "Detailed"] as LengthOption[]).map((opt) => (
                  <button
                    key={opt}
                    type="button"
                    className={`segmented-btn ${
                      length === opt ? "active" : ""
                    }`}
                    onClick={() => setLength(opt)}
                  >
                    {opt}
                  </button>
                ))}
              </div>
            </div>
          </div>
        </section>

        <button
          type="button"
          className="btn-primary"
          onClick={handleExplain}
          disabled={explaining}
        >
          {explaining ? (
            <>
              <Loader2 size={18} className="spin" />
              Explaining notice...
            </>
          ) : (
            <>
              <Sparkles size={18} />
              Explain this notice
            </>
          )}
        </button>

        <hr className="divider" />

        {/* Explanation Result */}
        <section>
          <h2 className="section-heading" style={{ marginBottom: 10 }}>
            Your explanation
          </h2>

          {explainError && (
            <div className="banner banner-error">
              <AlertTriangle size={18} style={{ flexShrink: 0 }} />
              <span>{explainError}</span>
            </div>
          )}

          {!explainError && !result && (
            <div className="result-panel">
              <div className="result-empty">
                Paste a notice or extract text from an image/PDF above, then
                click <strong>Explain this notice</strong>.
              </div>
            </div>
          )}

          {result && (
            <div className="result-panel">
              {!result.is_notice && (
                <div className="banner banner-warning">
                  <AlertTriangle size={18} style={{ flexShrink: 0 }} />
                  <strong>This text does not look like a notice.</strong>
                </div>
              )}

              <div className="result-meta">
                <span className="badge badge-type">
                  Type: {result.document_type.replace(/_/g, " ")}
                </span>
                <span className={`badge badge-urgency-${result.urgency}`}>
                  Urgency: {URGENCY_LABELS[result.urgency]}
                </span>
              </div>

              <div className="result-block">
                <h3>Summary</h3>
                <p className="summary-text">{result.summary}</p>
              </div>

              <div className="result-block">
                <h3>What you must do</h3>
                {result.action_items.length > 0 ? (
                  <ul className="action-list">
                    {result.action_items.map((item, idx) => (
                      <li key={idx} className="action-item">
                        <span style={{ display: "flex", gap: 8 }}>
                          <CheckCircle2
                            size={18}
                            style={{
                              flexShrink: 0,
                              marginTop: 2,
                              color: "#5b7c65",
                            }}
                          />
                          <span>{item.action}</span>
                        </span>
                        {item.deadline && (
                          <span className="action-deadline">
                            <CalendarClock size={14} />
                            Deadline: {item.deadline}
                          </span>
                        )}
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="summary-text">No action required.</p>
                )}
              </div>

              {result.difficult_terms.length > 0 && (
                <div className="result-block">
                  <h3>Difficult words</h3>
                  <ul className="term-list">
                    {result.difficult_terms.map((t, idx) => (
                      <li key={idx} className="term-item">
                        <strong>{t.term}</strong>: {t.meaning}
                        <span
                          className={`term-tag ${
                            t.from_glossary ? "" : "general"
                          }`}
                        >
                          {t.from_glossary ? "glossary" : "general knowledge"}
                        </span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {result.warnings.length > 0 && (
                <div className="result-block">
                  <h3>Warnings</h3>
                  <ul className="warning-list">
                    {result.warnings.map((w, idx) => (
                      <li key={idx} className="banner banner-warning">
                        <AlertTriangle size={17} style={{ flexShrink: 0 }} />
                        <span>{w}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              <p className="disclaimer">
                This is an explanation, not official advice. Confirm with the
                issuing office.
              </p>
            </div>
          )}
        </section>

        <hr className="divider" />

        {/* Follow-up Chat */}
        <section className="chat-box">
          <div>
            <h2 className="section-heading">Ask a follow-up question</h2>
            <p className="section-hint">
              Explain a notice first, then ask anything about its meaning,
              actions, or deadlines.
            </p>
          </div>

          <div className="chat-history">
            {chatHistory.length === 0 ? (
              <p className="chat-empty">
                No questions yet. Ask a question below or pick a suggestion.
              </p>
            ) : (
              chatHistory.map((turn, idx) => (
                <div key={idx} className={`chat-msg ${turn.role}`}>
                  {turn.content}
                </div>
              ))
            )}
            {chatLoading && (
              <div className="chat-msg assistant">
                <Loader2 size={16} className="spin" />
              </div>
            )}
          </div>

          <form
            className="chat-input-row"
            onSubmit={(e) => {
              e.preventDefault();
              handleSendChat();
            }}
          >
            <input
              type="text"
              className="chat-input"
              value={chatInput}
              onChange={(e) => setChatInput(e.target.value)}
              placeholder="e.g. Explain this notice line by line."
            />
            <button
              type="submit"
              className="btn-primary"
              disabled={chatLoading || !chatInput.trim()}
            >
              <Send size={16} />
              Ask
            </button>
          </form>

          <div className="sample-row">
            {CHAT_EXAMPLES.map((q) => (
              <button
                key={q}
                type="button"
                className="sample-btn"
                onClick={() => setChatInput(q)}
              >
                {q}
              </button>
            ))}
          </div>
        </section>
      </main>
    </div>
  );
}
