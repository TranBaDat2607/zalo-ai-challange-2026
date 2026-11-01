import os, sys, re
import pandas as pd

# Let's inspect all raw files in data/public_test/data
for bid in sorted(os.listdir('data/public_test/data')):
    bdir = os.path.join('data/public_test/data', bid)
    if not os.path.isdir(bdir):
        continue
    for fname in sorted(os.listdir(bdir)):
        if fname.endswith(('.csv', '.xlsx')):
            fpath = os.path.join(bdir, fname)
            # check for "cộng", "tổng", "total"
            try:
                if fname.endswith('.csv'):
                    with open(fpath, 'r', encoding='utf-8', errors='ignore') as fp:
                        for i, line in enumerate(fp):
                            if any(k in line.lower() for k in ['cộng ngày', 'tong cong', 'tổng cộng', 'tổng tháng', 'cong ngay']):
                                print(f"{bid}/{fname} line {i+1}: {line.strip()[:100]}")
                elif fname.endswith('.xlsx'):
                    import openpyxl
                    wb = openpyxl.load_workbook(fpath, read_only=True)
                    for sname in wb.sheetnames:
                        sheet = wb[sname]
                        for r_idx, row in enumerate(sheet.iter_rows(values_only=True)):
                            row_str = ' '.join(str(c) for c in row if c is not None).lower()
                            if any(k in row_str for k in ['cộng ngày', 'tổng cộng', 'tổng tháng', 'cong ngay']):
                                print(f"{bid}/{fname}[{sname}] row {r_idx+1}: {row_str[:100]}")
            except Exception as e:
                pass
