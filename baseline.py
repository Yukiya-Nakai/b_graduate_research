import json
import re
import string
from collections import Counter
from datasets import load_dataset
from tqdm import tqdm
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# ==========================================
# 1. 評価指標 (Metrics) 
# ==========================================
def normalize_answer(s: str) -> str:
    if not s:
        return ""
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)
    def white_space_fix(text):
        return ' '.join(text.split())
    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)
    return white_space_fix(remove_articles(remove_punc(str(s).lower())))

def exact_match_score(prediction: str, ground_truth: str) -> int:
    return 1 if normalize_answer(prediction) == normalize_answer(ground_truth) else 0

def f1_score(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    truth_tokens = normalize_answer(ground_truth).split()
    if not pred_tokens or not truth_tokens:
        return int(pred_tokens == truth_tokens)
    common_tokens = Counter(pred_tokens) & Counter(truth_tokens)
    num_same = sum(common_tokens.values())
    if num_same == 0:
        return 0.0
    precision = 1.0 * num_same / len(pred_tokens)
    recall = 1.0 * num_same / len(truth_tokens)
    return (2 * precision * recall) / (precision + recall)

# ==========================================
# 2. クリーンな推論評価パイプライン
# ==========================================
class CleanOracleEvaluator:
    def __init__(self, model_name: str = "llama3.1:8b", output_file: str = "clean_oracle_baseline.json"):
        # EOS無視による無限ループを防止するため num_predict=30 を設定
        self.llm = ChatOllama(model=model_name, temperature=0.0, num_predict=30)
        self.output_file = output_file
        
        template = """You are a highly precise QA system.
Based ONLY on the following context, answer the question.
CRITICAL INSTRUCTION: Output ONLY the concise answer (e.g., a specific entity, date, or name). Do not include any explanations, full sentences, or pleasantries.

Context:
{context}

Question: {question}
Answer:"""
        self.prompt = ChatPromptTemplate.from_template(template)
        self.chain = self.prompt | self.llm | StrOutputParser()

    def evaluate(self, dataset_name: str, split: str = "train", sample_size: int = 100):
        print(f"Loading and filtering {dataset_name} ({split})...")
        dataset = load_dataset(dataset_name, split=split).shuffle(seed=42)
        
        valid_samples = []
        # データセットから「正解が存在し、かつマルチホップな問題」だけを抽出
        for row in dataset:
            ans = row.get("answer")
            is_multihop = row.get("multihop", False)
            if ans and is_multihop:
                valid_samples.append(row)
            if len(valid_samples) >= sample_size:
                break
                
        print(f"\n--- Starting Clean Oracle Evaluation (N={len(valid_samples)}) ---")
        
        results_log = []
        total_em, total_f1 = 0.0, 0.0
        
        for i, row in enumerate(tqdm(valid_samples, desc="Evaluating")):
            question = row.get("question", "")
            ground_truth = str(row.get("answer", ""))
            
            context_data = row.get("context", "")
            context_text = "\n".join(context_data) if isinstance(context_data, list) else str(context_data)
            
            # 推論実行
            prediction = self.chain.invoke({"context": context_text, "question": question})
            
            em = exact_match_score(prediction, ground_truth)
            f1 = f1_score(prediction, ground_truth)
            total_em += em
            total_f1 += f1
            
            results_log.append({
                "question": question,
                "ground_truth": ground_truth,
                "prediction": prediction,
                "em": em,
                "f1": f1
            })

        avg_em = total_em / len(valid_samples)
        avg_f1 = total_f1 / len(valid_samples)
        
        with open(self.output_file, "w", encoding="utf-8") as f:
            json.dump({"metrics": {"EM": avg_em, "F1": avg_f1}, "logs": results_log}, f, ensure_ascii=False, indent=2)
            
        print("\n=== Clean Baseline Results ===")
        print(f"Exact Match (EM): {avg_em:.4f}")
        print(f"F1 Score:         {avg_f1:.4f}")
        print(f"Logs saved to: {self.output_file}")

if __name__ == "__main__":
    evaluator = CleanOracleEvaluator(model_name="llama3.1:8b")
    evaluator.evaluate(dataset_name="khaimaitien/qa-expert-multi-hop-qa-V1.0", split="train", sample_size=100)
