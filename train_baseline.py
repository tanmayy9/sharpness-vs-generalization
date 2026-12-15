import json, sys
from cnn import run

epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 30   # python train_baseline.py 2  for a quick test

logs = {}
logs["sgd"]  = run("sgd",  lr=0.01, batch_size=128, seed=0, epochs=epochs)
logs["adam"] = run("adam", lr=1e-3, batch_size=128, seed=0, epochs=epochs)

json.dump(logs, open("baseline_logs.json", "w"))

for name, log in logs.items():
    best = max(log, key=lambda r: r["va_a"])             # best epoch by VALIDATION accuracy
    print(f"{name}: best epoch {best['ep']}  val acc {best['va_a']:.3f}  test acc {best['te_a']:.3f}")