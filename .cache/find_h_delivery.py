import os

for root, dirs, files in os.walk('solver'):
    for f in files:
        if f.endswith('.py'):
            p = os.path.join(root, f)
            with open(p, 'r', encoding='utf-8') as fp:
                for i, line in enumerate(fp):
                    if 'def h_delivery' in line:
                        print(f"{p}:{i+1}: {line.strip()}")
