# test_models.py
import os

files = ["model1.pkl", "model2.pkl"]

for f in files:
    if os.path.exists(f):
        print(f"✅ {f} exists")
    else:
        print(f"❌ {f} is missing")
