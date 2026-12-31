"""Gradio app: Nepali-English Notice Explainer."""
from __future__ import annotations

from pathlib import Path

import gradio as gr

from rag import Retriever
from utils import NoticeResult, chat_followup, explain_notice, image_to_text, pdf_to_text

retriever = Retriever()

URGENCY_LABEL = {"low": "LOW", "medium": "MEDIUM", "high": "HIGH"}



CHAT_EXAMPLES = [
    "Explain this notice line by line.",
    "What are the most important things I need to know?",
    "What should I do next, and by when?",
]

APP_CSS = """
.gradio-container {
    max-width: 1080px !important;
    background: linear-gradient(180deg, #f5f8f5 0%, #fbfaf7 56%, #f8f8f4 100%);
    font-family: "Aptos", "Segoe UI", sans-serif !important;
}
.workspace-shell {
    gap: 20px !important;
    padding: 22px !important;
    margin: 18px auto 30px !important;
    border: 1px solid #e4e9e2 !important;
    border-radius: 28px !important;
    background: rgba(255, 255, 255, .76) !important;
    box-shadow: 0 18px 55px rgba(49, 73, 58, .08) !important;
}
.hero {
    padding: 25px 28px;
    margin: 0;
    border: 1px solid #e6ece3;
    border-radius: 21px;
    background: linear-gradient(120deg, #eff6ef, #faf5ea);
}
.hero-kicker {
    margin: 0 0 8px;
    color: #63836f;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: .14em;
    text-transform: uppercase;
}
.hero h1 {
    margin: 0;
    color: #344f41;
    font-size: clamp(30px, 5vw, 44px);
    letter-spacing: -.04em;
}
.hero p {
    max-width: 660px;
    margin: 10px 0 0;
    color: #68766d;
    font-size: 16px;
    line-height: 1.65;
}
.section-heading {
    margin: 0 0 2px;
    color: #455e4d;
    font-size: 17px;
    font-weight: 650;
}
.section-heading p {
    margin: 0;
}
.section-hint {
    margin: 0 0 10px;
    color: #7a857c;
    font-size: 13px;
}
.section-hint p {
    margin: 0;
}
.sample-button button {
    min-height: 44px;
    border: 1px solid #e2e8df !important;
    border-radius: 12px !important;
    background: #fbfcf9 !important;
    color: #587261 !important;
    font-weight: 600 !important;
}
.sample-button button:hover {
    border-color: #b7cbb9 !important;
    background: #f1f6ef !important;
}
.primary-action button {
    min-height: 50px;
    border: 1px solid #819985 !important;
    border-radius: 13px !important;
    background: #819985 !important;
    color: #fff !important;
    font-size: 16px !important;
    font-weight: 700 !important;
}
.primary-action button:hover {
    border-color: #6d8572 !important;
    background: #6d8572 !important;
}
.result-panel {
    padding: 18px;
    border: 1px solid #e5eae2;
    border-radius: 16px;
    background: rgba(250, 251, 248, .9);
}
.upload-accordion {
    margin: 0;
    overflow: hidden;
    border: 1px solid #e0e9df !important;
    border-radius: 16px !important;
    background: #f4f8f2 !important;
}
.upload-accordion > div:first-child {
    background: #edf4eb !important;
    color: #526d5b !important;
    font-weight: 700 !important;
}
.notice-uploader {
    padding: 10px !important;
    border: 2px dashed #a9c1ad !important;
    border-radius: 14px !important;
    background: #f4f8f2 !important;
}
.notice-uploader > div,
.notice-uploader .image-container,
.notice-uploader .wrap {
    border-radius: 10px !important;
    background: #f4f8f2 !important;
}
@media (max-width: 640px) {
    .workspace-shell { padding: 12px !important; border-radius: 20px !important; }
    .hero { padding: 22px 18px; }
}
"""

# Turn a validated notice result into the Markdown shown in the app.
def render(result: NoticeResult) -> str:
    lines = [f"### Summary\n{result.summary}",
             f"**Type:** {result.document_type}   |   **Urgency:** {URGENCY_LABEL[result.urgency]}"]
    if not result.is_notice:
        lines.insert(0, "**This text does not look like a notice.**")
    lines.append("### What you must do")
    if result.action_items:
        for a in result.action_items:
            lines.append(f"- {a.action}" + (f"  \n  Deadline: **{a.deadline}**" if a.deadline else ""))
    else:
        lines.append("- No action required.")
    if result.difficult_terms:
        lines.append("### Difficult words")
        for t in result.difficult_terms:
            tag = "glossary" if t.from_glossary else "general knowledge"
            lines.append(f"- **{t.term}**: {t.meaning} _(from {tag})_")
    if result.warnings:
        lines.append("### Warnings")
        lines += [f"- {w}" for w in result.warnings]
    lines.append("\n_This is an explanation, not official advice. Confirm with the issuing office._")
    return "\n".join(lines)


# Explain the submitted text and return the display and follow-up chat state.
def on_explain(notice, language, level, length):
    out = explain_notice(notice, retriever, language, level, length)
    if not out["ok"]:
        return f"**Error:** {out['error']}", "", None
    res: NoticeResult = out["result"]
    return render(res), notice.strip(), res.model_dump_json()


# Show extraction errors or place successfully extracted text in the textbox.
def show_extracted_text(out):
    if not out["ok"]:
        gr.Warning(out["error"])
        return gr.update()
    gr.Info("Text extracted. Check it and fix any mistakes before pressing Explain.")
    return out["text"]


# Choose the PDF or image text extractor based on the uploaded file extension.
def on_read_file(file_path):
    if not file_path:
        gr.Warning("Upload an image or PDF first.")
        return gr.update()
    if Path(file_path).suffix.lower() == ".pdf":
        out = pdf_to_text(file_path)
    else:
        out = image_to_text(file_path)
    return show_extracted_text(out)


# Show image uploads in the preview while leaving PDFs to the text extractor.
def preview_image(file_path):
    if file_path and Path(file_path).suffix.lower() != ".pdf":
        return file_path
    return None


# Answer a follow-up question and append the exchange to the chat history.
def on_chat(message, history, notice, result_json, language, level):
    history = history or []
    result = NoticeResult.model_validate_json(result_json) if result_json else None
    answer = chat_followup(message, history, notice or "", result, retriever, language, level)
    history = history + [{"role": "user", "content": message},
                         {"role": "assistant", "content": answer}]
    return history, ""


with gr.Blocks(
    title="Notice Saathi | Nepali-English Notice Explainer",
) as demo:
    with gr.Column(elem_classes=["workspace-shell"]):
        gr.HTML(
            """
            <header class="hero">
                <p class="hero-kicker">Nepali · English · Made clear</p>
                <h1>Notice Saathi</h1>
                <p>Understand official notices without the jargon. Get a plain-language summary,
                clear next steps, and the deadlines that matter.</p>
            </header>
            """
        )
        notice_state = gr.State("")
        result_state = gr.State(None)

        with gr.Accordion("1. Add your notice", open=True, elem_classes=["upload-accordion"]):
            gr.Markdown(
                "Choose an image or PDF under 10 MB. Scanned PDFs can be transcribed up to 10 pages. "
                "Review the extracted text before explaining it.",
                elem_classes=["section-hint"],
            )
            file_in = gr.File(
                label="Select or drop an image or PDF",
                file_types=["image", ".pdf"],
                type="filepath",
                elem_id="notice-file",
                elem_classes=["notice-uploader"],
            )
            image_preview = gr.Image(label="Uploaded Image", interactive=False)
            read_file_btn = gr.Button("Extract text")
            file_in.change(preview_image, [file_in], [image_preview])
        notice_in = gr.Textbox(
            label="Notice text",
            lines=6,
            placeholder="Paste a notice, bill, or circular here (Nepali, English, or mixed)...",
            elem_id="notice-input",
        )
        read_file_btn.click(on_read_file, [file_in], [notice_in])
        gr.Markdown("**Choose how to explain it**", elem_classes=["section-heading"])
        gr.Markdown("Pick a language and level of detail, then get a clear summary and next steps.",
                    elem_classes=["section-hint"])
        with gr.Row():
            language = gr.Dropdown(["English", "Simple Nepali"], value="English", label="Output language")
            level = gr.Radio(["Simple", "Normal"], value="Simple", label="Reading level")
            length = gr.Radio(["Short", "Detailed"], value="Short", label="Length")
        btn = gr.Button("Explain this notice", variant="primary", elem_classes=["primary-action"])
        gr.Markdown("---")
        gr.Markdown("**Your explanation**", elem_classes=["section-heading"])
        with gr.Column(elem_classes=["result-panel"]):
            out_md = gr.Markdown()
        btn.click(on_explain, [notice_in, language, level, length],
                  [out_md, notice_state, result_state])

        gr.Markdown("---")
        gr.Markdown("**Ask a follow-up question**", elem_classes=["section-heading"])
        gr.Markdown("Explain a notice first, then ask anything about its meaning, actions, or deadlines.",
                    elem_classes=["section-hint"])
        chatbot = gr.Chatbot(height=320)
        with gr.Row():
            msg = gr.Textbox(label="Your question", placeholder="e.g. Explain this notice line by line.", scale=8)
            ask_btn = gr.Button("Ask", variant="primary", scale=1, elem_classes=["primary-action"])
        with gr.Row():
            question_buttons = [
                gr.Button(question, elem_classes=["sample-button"])
                for question in CHAT_EXAMPLES
            ]
        for question_button, question in zip(question_buttons, CHAT_EXAMPLES):
            question_button.click(
                fn=lambda text=question: text,
                outputs=msg,
                show_progress="hidden",
            )
        msg.submit(on_chat, [msg, chatbot, notice_state, result_state, language, level], [chatbot, msg])
        ask_btn.click(on_chat, [msg, chatbot, notice_state, result_state, language, level], [chatbot, msg])

if __name__ == "__main__":
    demo.launch(
        theme=gr.themes.Soft(
            primary_hue="green",
            secondary_hue="amber",
            neutral_hue="slate",
        ),
        css=APP_CSS,
    )
