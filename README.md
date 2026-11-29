History-Paper-Analyzer
======================

**Offline, explainable grading of open-ended Sinhala history answers** (Grade 6–8 syllabus, Anuradhapura period).

Sri Lankan history exams are answered in Sinhala, in sentences, against a marking scheme. This project grades
such answers on a single laptop with no cloud API. A student's answer is checked against the marking
scheme, the textbook and a small domain ontology, and the system explains every mark it gives.

- **Rubric-driven partial credit**: marks are awarded per marking-scheme point, not by overall similarity.
- **Grounded in the textbook**: hybrid retrieval (Chroma vectors + BM25) over the Grade 6–8 history textbooks;
  explanation sentences cite the textbook passage they rely on, and any that don't are flagged.
- **Ontology checks**: entities and relations in the answer (kings, places, events and how they connect) are
  verified against `data/ontology/history_ontology_si.json`, and concepts the rubric expects but the answer
  lacks are listed for feedback.
- **Confidence-aware**: if retrieval confidence falls below 0.40, the score is penalised and flagged rather
  than trusted.
- **Fully local**: Llama 3 runs through Ollama; embeddings are a multilingual MiniLM model. Nothing leaves
  the machine.

## Results

Evaluated with `scripts/evaluate_demo_set.py` on 15 cases: 5 questions, each with a fully correct, a
half-correct and a wrong answer, marked out of 20 (`data/processed/evaluation_results_demo.json`).

| Metric | Value |
|---|---|
| Mean absolute error | 2.47 marks (of 20) |
| Within ±2 marks of the expected mark | 8 of 15 |
| Pearson correlation with the expected mark | 0.96 |
| Mean by answer type (expected → predicted) | correct 20 → 15.4 · half-correct 10 → 9.4 · wrong 0 → 2.2 |
| Explanation sentences grounded in a textbook passage | 454 of 589 (77%) |
| Ontology entity-relation matches fully or partly right | 15 of 16 |

The system separates strong, partial and wrong answers reliably and is most accurate on partial answers,
which is where partial credit matters. It is conservative on fully correct answers (15.4 instead of 20).
The test set is small and its expected marks take only three values (0, 10, 20), so the correlation mainly
reflects that three-way separation; a larger set of real student answers marked by teachers is the next
step. The full write-up is in [RESULTS_FILLED.md](RESULTS_FILLED.md).

## How it works

[`agents/workflow.py`](agents/workflow.py) runs a five-stage LangGraph pipeline:

1. **Retrieval**: hybrid vector + BM25 search over textbook chunks, with a confidence score capped at 1.0.
2. **Coverage**: which marking-scheme points the answer covers, checked against the retrieved passages.
3. **Scoring**: proportional marks per rubric point, plus ontology entity-relation checks.
4. **Explanation**: Llama 3 (temperature 0) explains the mark in Sinhala.
5. **Evidence enforcement**: every explanation sentence that cannot be tied to a textbook passage is
   marked `[UNVERIFIED]`, and the share of grounded sentences is reported with the mark.

## Repository layout

- [`agents/workflow.py`](agents/workflow.py): the pipeline and its `POLICY` settings (top-k, confidence threshold, prompts)
- [`streamlit_app.py`](streamlit_app.py): UI to pick a question, paste an answer and watch each stage run
- [`data/question_bank_si.json`](data/question_bank_si.json): questions, marking schemes and sample answers
- [`data/ontology/history_ontology_si.json`](data/ontology/history_ontology_si.json): the domain ontology
- [`data/raw/`](data/raw/) and [`data/processed/`](data/processed/): the textbooks (PDF and extracted Unicode text) and evaluation output
- [`scripts/`](scripts/): PDF extraction, vector DB build and the evaluation harness

## Running it

Requirements: Python 3.10+, and [Ollama](https://ollama.com) with the Llama 3 model.

```bash
ollama pull llama3                     # once; keep Ollama running

python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python scripts/build_vector_db.py      # once: builds data/vector_db/ from data/processed/ (not committed)
streamlit run streamlit_app.py         # the grading UI
```

Re-run the evaluation (writes `data/processed/evaluation_results_demo.json`):

```bash
python scripts/evaluate_demo_set.py
```

Grade one answer from Python:

```python
import json
from agents.workflow import run_single_case

q = json.load(open("data/question_bank_si.json", encoding="utf-8"))[0]
result = run_single_case(
    question=q["question_si"],
    student_answer=q["sample_answers"]["correct_100"],
    marking_guide=json.dumps(q, ensure_ascii=False),
)
print(result["final_score"], result["retrieval_confidence"])
```

`test_fixes.py` is a smoke test of the full pipeline (it needs Ollama running and the vector DB built).

### Troubleshooting

- `ModuleNotFoundError` for a LangChain package: `pip install langchain-core langchain-ollama langchain-chroma`.
- If `transformers` tries to import vision models you don't need, install `torchvision` or pin `transformers`.
- Grading one answer takes a few minutes on a laptop CPU (about 4.5 minutes on average in the evaluation run).

## Limitations

- Covers one period of the Grade 6–8 syllabus; the ontology and question bank would need extending for others.
- Evaluated on 15 constructed answers, not yet on real student scripts marked by teachers.
- Under-scores fully correct answers; slightly over-credits wrong answers through loose ontology matches.

## Author

Dinuka Wickramasinghe ([@Wicky2002](https://github.com/Wicky2002)), BSc (Hons) Computer Science, General Sir John Kotelawala Defence University.
