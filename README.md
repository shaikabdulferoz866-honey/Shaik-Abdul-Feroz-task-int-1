# ShopAssist – Chatbots

An educational English-language customer-support chatbot using NLTK tokenization, word unigram/bigram TF-IDF and Logistic Regression, with a FastAPI API and HTML/JavaScript interface. Responses describe a fictional shop: no account access, real orders, payment processing, or human-agent connection. No external API keys, TensorFlow or paid services are required.

## Setup

Use Python 3.11–3.13 and open this directory in a terminal. Create a virtual environment if desired (`python -m venv .venv`). Activate it on Windows using `.venv\Scripts\activate` or on macOS/Linux using `source .venv/bin/activate`.

```bash
python -m pip install -r requirements.txt
python train.py
python -m unittest discover -s tests -v
python app.py
```

Visit http://127.0.0.1:8000 for the chatbot, or http://127.0.0.1:8000/docs for interactive API documentation. Stop the server with Ctrl+C. The notebook `chatbots.ipynb` also reproduces training and evaluation. To open it, use `jupyter notebook` from the project folder.

## Data and design

`data/intents.json` contains 96 original, manually authored training utterances, 12 per intent, and eight canned responses. `data/evaluation.json` contains 32 validation and 40 test messages (including eight unrelated messages in each split). No external dataset was downloaded or used. All examples and store policies are fictional and may be used with this project. Exact normalized duplicates across splits are rejected. Training cleaning validates labels and responses, removes URLs and punctuation, normalizes Unicode, tokenizes text and removes duplicate utterances. No missing/duplicate training rows occurred in the supplied dataset; these are tested with injected edge cases. Length is visualized, and unusual lengths are not automatically deleted.

Pipeline: text → normalization/tokenization → TF-IDF → Logistic Regression → validation-selected rejection threshold → canned response. A client-side previous-intent field supports 'repeat that'. Low model scores or entirely out-of-vocabulary text trigger a fallback. Scores are not calibrated probabilities of correctness. The validation threshold is selected using macro F1 on the validation split only. Four-fold stratified CV measures known-intent performance on training data, independently of the held-out test set. No test samples are fitted. All data is hand-authored by the same authoring process; independent external paraphrases are necessary for real-world assessment.

## API

`POST /api/chat` with JSON `{"message":"track my order","previous_intent":null}` returns `intent`, `reply`, `score`, and `mode`. `previous_intent` is optional and can be used to repeat a recognized answer. `GET /health` reports server availability. Empty, punctuation-only and overlong input returns 400; wrong JSON types return 422. The UI uses textContent rather than inserting user HTML. Server binds only to localhost; do not expose publicly without authentication, rate limiting, privacy protections, monitoring and production review. Only load trusted joblib artifacts or retrain locally.

## Recorded results

| Metric | Value |
|---|---:|
| Known intent classes | 8 |
| Training examples | 96 |
| Validation examples | 32 |
| Test examples | 40 |
| Training CV macro F1 (known intents) | 0.8605 |
| Validation-selected threshold | 0.35 |
| Test accuracy (including fallback) | 87.50% (35/40) |
| Test macro F1 (9 labels) | 0.8861 |
| Known-intent accuracy | 93.75% (30/32) |
| Known-intent coverage (not rejected) | 96.875% (31/32) |
| Accuracy among accepted known messages | 96.77% (30/31) |
| Unknown rejection | 62.50% (5/8) |

### Insights

1. Training data are evenly balanced across all eight classes.
2. The test score demonstrates basic function on a small authored set, not reliable customer-support performance.
3. Known-intent coverage is high, but one known message was rejected and one was misclassified.
4. Three of eight unrelated messages were incorrectly accepted. An expanded independent out-of-scope set and calibrated rejection would be needed before use.
5. Threshold selection changes coverage and rejection; validation results guide the choice without fitting on test examples.
6. Canned responses prevent invented store policies, while the intent classifier can still select the wrong answer.

## Outputs

- Five charts: class balance, utterance lengths, confusion matrix, intent precision/recall/F1, threshold sweep.
- CSVs: cleaned training set, test predictions, per-intent report, validation threshold sweep.
- `metrics.json`, `cleaning_log.json`, `test_log.txt`, trained `chatbot.joblib`.
- `outputs/web_app_screenshot.png` and `outputs/demo.gif`: recorded actual API responses rendered in the application layout. Browser network navigation was restricted in the build environment; live browser fetch remains to be tested locally.

![Recorded chatbot demonstration](outputs/web_app_screenshot.png)

## Tests and limitations

17 automated tests passed for input cleaning, dataset validation, model inference, unknown input, context repeat and API status codes. The notebook executed successfully. No real customer data, broad external test set, or production evaluation is included. This system only supports eight fictional store intents and is not a general-purpose generative AI chatbot. Sarcasm, ambiguous requests and multi-intent questions can fail.

## GitHub submission

Create a public repository `customer-support-chatbot` at https://github.com/new. Run `git init`, `git add .`, `git commit -m "Build customer support chatbot"`, `git branch -M main`, `git remote add origin https://github.com/YOUR_USERNAME/customer-support-chatbot.git`, then `git push -u origin main`. Replace YOUR_USERNAME with your actual GitHub username. Review outputs before publishing. Submit the actual repository URL. No repository has been created by this package.

## References

- https://fastapi.tiangolo.com/tutorial/
- https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction
- https://scikit-learn.org/stable/modules/model_evaluation.html
- https://www.nltk.org/api/nltk.tokenize.html
- https://pandas.pydata.org/docs/user_guide/
- https://docs.github.com/en/get-started
