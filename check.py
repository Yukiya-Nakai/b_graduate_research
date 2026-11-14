from datasets import load_dataset

# データセットのロード（評価時と同じseedでシャッフル）
dataset = load_dataset("khaimaitien/qa-expert-multi-hop-qa-V1.0", split="train").shuffle(seed=42)

print("=== Ground Truthが空文字だったレコード (インデックス 0) ===")
print(dataset[0])

print("\n=== Ground Truthが存在したレコード (インデックス 16) ===")
print(dataset[16])
