import docx
import os

def extract_text(file_path):
    doc = docx.Document(file_path)
    full_text = []
    
    # Extract text from paragraphs
    for para in doc.paragraphs:
        if para.text.strip():
            full_text.append(para.text)
    
    # Extract text from tables
    for table in doc.tables:
        for row in table.rows:
            row_text = []
            for cell in row.cells:
                # Avoid duplicate text if cells are merged
                cell_text = cell.text.strip()
                if cell_text and (not row_text or cell_text != row_text[-1]):
                    row_text.append(cell_text)
            if row_text:
                full_text.append(" | ".join(row_text))
                
    return '\n'.join(full_text)

if __name__ == "__main__":
    report_path = r"D:\biyesheji\bishe\2026届开题报告-312200500马铄淮.docx"
    content = extract_text(report_path)
    # Use the current working directory for the output file
    output_path = os.path.join(os.getcwd(), "report_content.txt")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"Content extracted to {output_path}")
