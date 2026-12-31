# Notice Explainer (Nepali-English)

A Gradio app that explains difficult Nepali or English notices, bills and circulars in simple language, lists what the user must do and by when, and answers follow-up questions.

## 1. Problem statement
- **User:** ordinary people in Nepal: students, parents, small shop owners, first-time bank or tax office visitors.
- **Problem:** official notices (bank KYC, electricity disconnection, college exam forms, tax reminders) use heavy Nepali or English. People miss deadlines or depend on someone else to read them.
- **Why AI helps:** an LLM rewrites hard text in simple words and extracts actions and deadlines. RAG over a glossary of official terms keeps the definitions tied to written sources, not model guesses.

## 2. Features
- Paste a notice, get: summary, document type, urgency, action items with deadlines, difficult words, warnings.
- Options: output language (English or simple Nepali), reading level (simple or normal), length (short or detailed).
- Image and PDF input: upload a photo or PDF under 10 MB. Images are transcribed by a vision model. PDFs use embedded text when available and vision transcription for scanned pages (up to 10 scanned pages). The extracted text is editable before it is explained.
- Follow-up chat with an Ask button, suggested questions (such as a line-by-line explanation), and memory of the notice and last 6 turns.
- RAG: 13 glossary and sample documents (126 chunks) in `data/`, embedded with `paraphrase-multilingual-MiniLM-L12-v2` and stored in Chroma. Relevant entries are added as context for the model.

## 3. How it works
```
notice text
   |-- (optional) image -> resize -> vision model -> transcribed text (user can edit)
   |-- (optional) PDF -> extract embedded text and/or transcribe scanned pages
   |-- clean and length check
   |-- RAG: embed notice -> Chroma -> top glossary chunks
   |-- prompt = rules + options + glossary + <notice>
   |-- LLM (Groq or OpenRouter, OpenAI-compatible SDK) -> JSON
   |-- parse (extract_json) -> validate (Pydantic) -> retry up to 3x on failure
   |-- code guardrails: injection warning, deadline grounding check, not-a-notice cleanup
   |-- Gradio UI
```

## 4. Setup
```bash
git clone <your-repo-url>
cd notice-explainer
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
# open .env and paste your GROQ_API_KEY
python app.py
```
Open the local URL printed in the terminal (usually http://127.0.0.1:7860). The first run downloads the embedding model (about 470 MB) and needs internet.

Groq uses `qwen/qwen3.8-27b` by default for both notice explanations and image reading. To change the text or vision model, set `LLM_MODEL` or `VISION_MODEL` in `.env`. Check Groq's [supported models](https://console.groq.com/docs/models) and [vision models](https://console.groq.com/docs/vision) if you get a model error.

Get a free key: https://console.groq.com/keys (Groq) or https://openrouter.ai/keys (OpenRouter, set `LLM_PROVIDER=openrouter`).

## 5. Project structure
```
app.py            Gradio UI
prompts.py        all prompts (current version v5)
utils.py          API call, JSON parsing, Pydantic schema, guardrails, chat
rag.py            chunking, embeddings, Chroma retrieval, keyword fallback
data/             13 glossary and sample notice documents
tests/            test_cases.json, run_eval.py, test_units.py, results.csv
prompt_log.md     prompt versions and results
reflection.md     one-page reflection
```

## 6. Testing
- Offline unit tests (no key): `pytest -q`. Covers parsing, validation, retry, injection flag, deadline check, retrieval, chat memory.
- Upload tests (manual): a clear printed image, a phone photo of a Nepali notice, a text-based PDF, a scanned PDF, and a blurry or cropped image. Record whether the extracted text was correct in `tests/results.csv` notes.
- Live evaluation: `python tests/run_eval.py` runs 10 cases (7 normal, 3 tricky) and writes `tests/results.csv`. Fill the manual score and failure note columns.

### Results (fill in after running)
| Metric | Value |
|---|---|
| Automatic checks passed | __ / 10 |
| Manual: correct / partial / wrong | __ / __ / __ |
| Tricky cases passed | __ / 3 |

### Failures found (fill in)
1. 
2. 
3. 

## 7. Screenshots
Add your own screenshots to a `screenshots/` folder and link them here:
- `screenshots/explain_tab.png`
- `screenshots/followup_chat.png`
- `screenshots/tricky_injection.png`

## 8. Limits
- Not legal, financial, or medical advice. It only explains what the text says.
- The glossary is small (13 documents). Terms outside it are explained from model knowledge and marked "general knowledge".
- Image and scanned-PDF transcription depends on a vision model. Blurry, cropped, handwritten or low-light pages can give wrong text. Always check extracted text before pressing Explain. PDFs are limited to 10 MB, and OCR is limited to 10 scanned pages per upload.
- Nepali output quality depends on the model and can contain awkward phrasing.
- Bikram Sambat dates are copied as written and never converted.
- Free API tiers have rate limits.

## 9. Lessons learned (write your own)
- 
- 
- 

## 10. Deploy
Hugging Face Spaces: create a Space with SDK "Gradio", upload these files, add `GROQ_API_KEY` under Settings > Secrets. Do not upload `.env`.
