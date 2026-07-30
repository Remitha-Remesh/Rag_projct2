





import nltk
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
from bert_score import score as bert_score

# Ensure required NLTK resources
try:
    nltk.data.find("tokenizers/punkt")
except LookupError:
    nltk.download("punkt")

try:
    nltk.data.find("corpora/wordnet")
except LookupError:
    nltk.download("wordnet")
    nltk.download("omw-1.4")


def evaluate_answer(predicted: str, reference: str) -> dict:
    evaluation = {}

    # ---------------- ROUGE-L ----------------
    try:
        rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        rouge_result = rouge.score(reference, predicted)
        evaluation["rougeL"] = round(rouge_result["rougeL"].fmeasure, 4)
    except Exception:
        evaluation["rougeL"] = 0.0

    # ---------------- BLEU ----------------
    try:
        smoothie = SmoothingFunction().method4
        bleu = sentence_bleu(
            [reference.split()] if reference.strip() else [["dummy"]],
            predicted.split() if predicted.strip() else ["dummy"],
            smoothing_function=smoothie
        )
        evaluation["bleu"] = round(bleu, 2)
    except Exception:
        evaluation["bleu"] = 0.0

    # ---------------- METEOR ----------------
    try:
        if predicted.strip() and reference.strip():
            meteor = meteor_score(
                [reference.split()],
                predicted.split()
            )
            print(reference.split())
            evaluation["meteor"] = round(meteor, 4)
        else:
            evaluation["meteor"] = 0.0
    except Exception:
        evaluation["meteor"] = 0.0


    return evaluation





