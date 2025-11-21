from pathlib import Path
import hashlib

dataset = Path("data/samples/samples.csv")
out = Path("data/models/DATASET.SHA256")

out.parent.mkdir(parents=True, exist_ok=True)

sha = hashlib.sha256(dataset.read_bytes()).hexdigest()
out.write_text(sha, encoding="utf-8")

print("Dataset frozen.")
print("SHA256:", sha)
print("Saved to:", out)
