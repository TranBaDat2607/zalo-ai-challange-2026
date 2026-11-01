import os

for root, dirs, files in os.walk('solver'):
    for f in files:
        if f.endswith('.py'):
            p = os.path.join(root, f)
            with open(p, 'r', encoding='utf-8') as fp:
                for line in fp:
                    if "['valid']" in line or '["valid"]' in line:
                        print(f"{p}: {line.strip()}")
