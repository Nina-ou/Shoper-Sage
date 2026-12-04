import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

model_path = r"D:\user\modelscope_cache\models\rerank"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(
    model_path,
    torch_dtype=torch.float32,
)
model = model.to("cpu")
model.eval()

pairs = [
    ["烫金机怎么样", "Brother HAK180无版烫金机，适合贺卡请柬、个性化请柬定制"],
    ["烫金机怎么样", "今天天气很好"]
]

with torch.no_grad():
    inputs = tokenizer(
        pairs,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt"
    )
    outputs = model(**inputs)
    scores = outputs.logits.squeeze().float().cpu().numpy().tolist()

print("scores: ", scores)
