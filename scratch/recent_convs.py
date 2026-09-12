import os, json, sys

brain = r"C:\Users\dani9\.gemini\antigravity-ide\brain"
conv_times = []

for d in os.listdir(brain):
    log_dir = os.path.join(brain, d, ".system_generated", "logs")
    t_path = os.path.join(log_dir, "transcript.jsonl")
    if os.path.exists(t_path):
        try:
            with open(t_path, 'r', encoding='utf-8', errors='ignore') as fp:
                first_line = fp.readline()
                if first_line:
                    obj = json.loads(first_line)
                    conv_times.append((d, obj.get('created_at', '')))
        except:
            pass

conv_times.sort(key=lambda x: x[1])
for d, ts in conv_times[-15:]:
    print(f"{ts}: {d}")
