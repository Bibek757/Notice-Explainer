import type {
  ChatTurn,
  ExplainResponse,
  ExtractResponse,
  LanguageOption,
  LengthOption,
  LevelOption,
  NoticeResult,
} from "./types";

export async function extractFile(file: File): Promise<ExtractResponse> {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch("/api/extract", {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    return {
      ok: false,
      text: "",
      error: `Upload failed (${res.status}). Make sure the backend server is running.`,
    };
  }
  return res.json();
}

export async function explainNotice(payload: {
  notice: string;
  language: LanguageOption;
  level: LevelOption;
  length: LengthOption;
}): Promise<ExplainResponse> {
  const res = await fetch("/api/explain", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    return {
      ok: false,
      result: null,
      error: `Request failed (${res.status}). Make sure the backend server is running.`,
    };
  }
  return res.json();
}

export async function askFollowup(payload: {
  message: string;
  history: ChatTurn[];
  notice: string;
  result: NoticeResult | null;
  language: LanguageOption;
  level: LevelOption;
}): Promise<{ answer: string }> {
  const res = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    return {
      answer: `API error (${res.status}). Make sure the backend server is running.`,
    };
  }
  return res.json();
}
