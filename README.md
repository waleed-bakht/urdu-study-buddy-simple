# Urdu / Roman Urdu Study Buddy AI

**A simple study chatbot that searches a student's own notes and answers in English, Roman Urdu, or Urdu script.** The Streamlit app reads PDF and TXT files, finds matching passages, classifies the student's request, and asks a Groq-hosted language model to write a cited answer.

**Team:** Muhammad Waleed Bakht (01-134242-099), Laiba Sajid (01-134242-056)  
**Course:** AI 5C, Bahria University Islamabad  
**Instructor:** Ms Afrah Naeem  
**GitHub:** [urdu-study-buddy-ai](https://github.com/waleed-bakht/urdu-study-buddy-ai)

## The simple two-file version

The app code is in one file, `study_buddy.py`, and this guide is the only other required project file. The original trained TF-IDF + Logistic Regression model is compressed and embedded in the Python file. The app can therefore classify questions without a separate `.joblib` file. If an `artifacts/query_classifier.joblib` file is beside the app, it uses that saved file; otherwise, it loads the embedded copy.

Python libraries still need to be installed, and live answer generation needs a Groq API key. The multilingual embedding model is downloaded the first time documents are indexed if it is not already cached. These are software/service requirements, not extra project source files.

The full development project is kept separately in the GitHub repository/workspace. It contains the original modular code, training scripts, dataset, provenance, tests, and evaluation records. Keep that backup when reproducibility or retraining is needed. The small two-file copy is for a simple app submission and demo.

## The problem and project goals

Students often have lecture material in PDFs and text files. They may want a definition, an explanation, a summary, MCQs, revision notes, or a comparison. They may ask in English, Roman Urdu, or Urdu script. Exact keyword search can miss different wording. A general language model can also produce an answer that is not supported by the student's notes.

Study Buddy aims to:

1. Read text-based PDF and TXT course notes.
2. Find passages related to a student's question.
3. Recognize one of six study intents.
4. Generate an answer in the user's language and writing script.
5. Show the source filename and PDF page when available.

## How it works

```text
PDF/TXT notes -> extract text and page labels -> split into overlapping pieces
              -> multilingual embeddings -> FAISS finds matching passages

Question -> TF-IDF + Logistic Regression predicts the requested study intent
         -> language/script instructions + question + passages go to Groq
         -> answer and source references appear in the Streamlit chat
```

### Documents and chunks

PyMuPDF reads selectable text from each PDF page. TXT files are read as UTF-8. The app keeps the actual filename and PDF page number with the extracted text. Long pages are split into pieces of up to 900 characters, with a 150-character overlap so nearby pieces share some context.

Uploaded PDF bytes are read directly. TXT bytes are also read directly. This avoids temporary-file access problems on Windows. Image-only scanned PDFs have no selectable text; OCR must be done before uploading. The app does not perform OCR.

### Retrieval-augmented generation (RAG)

RAG means **find supporting notes first, then generate an answer from them**. A pretrained multilingual Sentence Transformer converts each note piece and the question into vectors (lists of numbers). FAISS searches the vectors and returns up to four likely matches by default. Since the vectors are normalized, their inner product works like cosine similarity. A score under 0.15 is treated as not relevant enough; this is a practical cutoff, not a calibrated probability.

The language model receives the question, the requested answer style, and source-labeled passages such as `[Source 1: lecture.pdf, page 3]`. The model is instructed to use the supplied notes for factual claims and not invent sources. If no useful passage is found, the app says so instead of asking the model to guess.

The project also has a character TF-IDF search baseline for evaluation. That is separate from the word TF-IDF used by the intent classifier.

### Intent classifier

The classifier chooses the kind of response the student requested. It uses word TF-IDF features: single words and two-word phrases become weighted clues. Logistic Regression uses those features to choose a label.

| Intent | Meaning | Example |
|---|---|---|
| `concept_explanation` | Explain how or why an idea works | Explain binary search |
| `definition` | Say what a term means | What is an algorithm? |
| `summary` | Shorten existing material | Summarize this chapter |
| `mcq` | Create multiple-choice questions | Make 10 MCQs about sorting |
| `notes` | Prepare revision notes | Prepare notes on operating systems |
| `comparison` | Explain similarities or differences | Compare BFS and DFS |

The saved model is the existing Logistic Regression pipeline. Multinomial Naive Bayes is trained in the full project as a comparison, but the app's default model remains Logistic Regression. The trained pipeline includes the fitted TF-IDF vectorizer and classifier together.

### Languages

Urdu-script characters are detected first. Otherwise, the app looks for common Roman Urdu words such as `kia`, `hai`, or `samjhao`. If it finds none, it chooses English. The answer prompt tells the model to preserve the user's language and script. Roman Urdu instructions explicitly prohibit Hindi and Devanagari. This is a simple cue-based detector; short or unusual Roman Urdu wording can be ambiguous.

### Groq's role

Groq provides the hosted pretrained language model that writes the response. The app sends the question and retrieved note passages to Groq. This project trains the intent classifier only; it does not train the sentence embedding model or the Groq language model. The response can still contain errors, so check important information against the cited notes.

## Dataset and model evaluation

The full project dataset contains **305 examples**. It is not accurate to say all examples were collected from the Internet.

| Origin | Examples | Explanation |
|---|---:|---|
| Original project examples | 72 | Manually authored examples retained from the existing project |
| Databricks Dolly 15k | 7 | Public English prompts that genuinely matched a target intent |
| Assistant-authored supplement | 226 | Extra prompts clearly marked as assistant-authored, not Internet-collected |
| **Total** | **305** | Final prepared dataset |

| Intent | Count |  | Language/script | Count |
|---|---:|---|---|---:|
| `concept_explanation` | 50 | English | 201 |
| `definition` | 50 | Roman Urdu | 68 |
| `summary` | 50 | Urdu script | 36 |
| `mcq` | 50 |  |  |
| `notes` | 50 |  |  |
| `comparison` | 55 |  |  |

Other public datasets were inspected and excluded when their labels did not mean the same thing as a Study Buddy request. For example, a computer-science question inside an MCQ exam dataset is not automatically a request to generate MCQs. The full-project `data/dataset_sources.csv` and `data/dataset_provenance.csv` record source details, licenses, labels, language, and inclusion decisions.

The full project prepares the data, removes exact/near duplicates, and keeps known translations together. It uses a fixed-seed, group-aware 80/20 split: 244 training examples and 61 test examples. Three-fold cross-validation on training data selects the app's default model; the test set is not used to select it.

Latest saved evaluation snapshot:

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.902 | 0.904 | 0.902 | 0.901 |
| Multinomial Naive Bayes | 0.787 | 0.801 | 0.785 | 0.787 |
| Majority baseline | 0.180 | 0.030 | 0.167 | 0.051 |

On this 61-example test set, Logistic Regression scores higher than Naive Bayes. These are small-project results, not a guarantee for real students or every subject. A six-question/four-passage retrieval smoke test gave both the character TF-IDF and embedding/FAISS methods Precision@3 = 0.333, Recall@3 = 1.000, and MRR = 1.000. That tiny benchmark cannot establish broad retrieval quality.

## Install on Windows

Use 64-bit Python 3.10 or newer. Open PowerShell in the folder containing `study_buddy.py` and `README.md`:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install streamlit scikit-learn==1.9.1 numpy joblib PyMuPDF sentence-transformers faiss-cpu groq python-dotenv
```

FAISS, PyTorch, and Sentence Transformers need compatible 64-bit wheels. The app uses the existing trained classifier embedded in the code. Internet is needed the first time the multilingual embedding model is downloaded.

## Add your Groq API key safely

The app sidebar has a password field named **Groq API key (kept for this session)**. Enter your own key there. It stays in the current Streamlit session and is not written into the Python file or README.

You can also set a temporary environment variable in PowerShell before launch:

```powershell
$env:GROQ_API_KEY = "your_own_key_here"
```

Do not publish the key or include it in screenshots. A local `.env` file is optional if you already use one, but it is not needed by the two-file submission.

## Run the app

```powershell
streamlit run study_buddy.py
```

1. In the browser page that opens, use the sidebar to upload one or more PDF or TXT files.
2. Click **Index documents** and wait for the success message.
3. Enter a question in English, Roman Urdu, or Urdu script.
4. Check the source filename and page displayed below the answer.

Example questions:

- `What is an algorithm?`
- `algorithm kia hota hai?`
- `الگورتھم کیا ہوتا ہے؟`
- `Compare BFS and DFS.`
- `Make 5 MCQs about operating systems.`
- `Summarize this chapter.`

Without indexed notes, the chat tells you to upload and index material first. If the notes do not contain a relevant passage, the app says it could not find the information.

## Full project backup and training

The simple two-file copy is for running the app and does not contain the training dataset or training scripts. The full project backup on GitHub/workspace retains them. From that full project folder, the classifier experiment can be reproduced with:

```powershell
python -m training.prepare_dataset
python -m training.train_model
python -m training.evaluate_model
python -m training.evaluate_retrieval
pytest
```

The full-project `requirements.txt` is the dependency list for training, evaluation, and tests. `artifacts/query_classifier.joblib` is the separate original model file; the two-file Python app has a compressed copy of the same saved pipeline embedded inside it. If you retrain, the full-project app can load the new file from the `artifacts` folder.

## Troubleshooting and limitations

| Problem | What to do |
|---|---|
| Package install fails | Use 64-bit Python and compatible FAISS/PyTorch packages. |
| Groq API key missing | Enter a key in the sidebar or set `GROQ_API_KEY`. |
| PDF cannot be read | Check that it opens in a PDF reader; it may be damaged or encrypted. |
| PDF has no selectable text | OCR the scan using another tool, then upload the searchable PDF. |
| Search finds nothing | Confirm the topic is in the uploaded notes and that indexing completed. |
| Roman Urdu is answered in the wrong language | Try adding common Roman Urdu wording; the detector uses phrase markers. |

Known limitations: the dataset is small and mostly assistant-authored beyond the original examples; Urdu-script and Roman Urdu additions need native-speaker review; the test set and retrieval benchmark are small; the language detector is a heuristic; scanned PDFs need external OCR; and Groq answers should be checked against cited notes.

## Technologies

Python, Streamlit, scikit-learn, TF-IDF, Logistic Regression, Multinomial Naive Bayes, PyMuPDF, Sentence Transformers, FAISS, Groq, NumPy, joblib, and python-dotenv.
