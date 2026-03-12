import sys
import subprocess
import os

try:
    from docx import Document
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "python-docx"])
    from docx import Document

doc_path = r"D:\biyesheji\bishe\2026届开题报告-312200500马铄淮.docx"
doc = Document(doc_path)
text = []
for p in doc.paragraphs:
    if p.text.strip():
        text.append(p.text)

for table in doc.tables:
    for row in table.rows:
        row_data = [cell.text.replace("\n", " ").strip() for cell in row.cells if cell.text.strip()]
        if row_data:
            text.append("\t".join(row_data))

output_path = r"D:\biyesheji\bishe\temp_report.txt"
with open(output_path, "w", encoding='utf-8') as f:
    f.write('\n'.join(text))

print(f"Document extracted to {output_path}")
