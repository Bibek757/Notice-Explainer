export type LanguageOption = "English" | "Simple Nepali";
export type LevelOption = "Simple" | "Normal";
export type LengthOption = "Short" | "Detailed";

export interface ActionItem {
  action: string;
  deadline: string | null;
}

export interface DifficultTerm {
  term: string;
  meaning: string;
  from_glossary: boolean;
}

export interface NoticeResult {
  is_notice: boolean;
  document_type: string;
  summary: string;
  urgency: "low" | "medium" | "high";
  action_items: ActionItem[];
  difficult_terms: DifficultTerm[];
  warnings: string[];
}

export interface ChatTurn {
  role: "user" | "assistant";
  content: string;
}

export interface ExtractResponse {
  ok: boolean;
  text: string;
  error: string | null;
}

export interface ExplainResponse {
  ok: boolean;
  result: NoticeResult | null;
  error: string | null;
}
