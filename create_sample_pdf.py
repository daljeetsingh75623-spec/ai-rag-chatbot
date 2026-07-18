"""
Generate a sample PDF for testing the PDF loader.
Creates a simple multi-page PDF with realistic content.
"""
from pathlib import Path

# Minimal PDF structure — no external libraries needed
PDF_CONTENT = b"""%PDF-1.4
1 0 obj
<< /Type /Catalog /Pages 2 0 R >>
endobj

2 0 obj
<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>
endobj

3 0 obj
<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]
   /Contents 5 0 R /Resources << /Font << /F1 7 0 R >> >> >>
endobj

4 0 obj
<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]
   /Contents 6 0 R /Resources << /Font << /F1 7 0 R >> >> >>
endobj

5 0 obj
<< /Length 510 >>
stream
BT
/F1 24 Tf
50 720 Td
(TechCorp Annual Report 2024) Tj
/F1 14 Tf
0 -40 Td
(Company Overview) Tj
/F1 12 Tf
0 -30 Td
(TechCorp is a leading technology company specializing in cloud) Tj
0 -20 Td
(computing and artificial intelligence solutions. Founded in 2015,) Tj
0 -20 Td
(the company has grown to serve over 10000 enterprise customers.) Tj
0 -30 Td
(Financial Performance) Tj
0 -20 Td
(In fiscal year 2024, TechCorp reported total revenue of 45.2) Tj
0 -20 Td
(million dollars, representing a 23 percent increase from the) Tj
0 -20 Td
(previous year. Net income reached 8.7 million dollars with a) Tj
0 -20 Td
(profit margin of 19.2 percent.) Tj
ET
endstream
endobj

6 0 obj
<< /Length 440 >>
stream
BT
/F1 24 Tf
50 720 Td
(TechCorp Annual Report 2024) Tj
/F1 14 Tf
0 -40 Td
(Growth Strategy) Tj
/F1 12 Tf
0 -30 Td
(TechCorp plans to expand into European markets in 2025 with) Tj
0 -20 Td
(an initial investment of 12 million dollars. The company will) Tj
0 -20 Td
(open new offices in London and Berlin by Q3 2025.) Tj
0 -30 Td
(Employee Growth) Tj
0 -20 Td
(The company grew its workforce from 450 to 620 employees) Tj
0 -20 Td
(during 2024. Engineering roles represent 65 percent of total) Tj
0 -20 Td
(headcount. Average employee tenure is 3.2 years.) Tj
ET
endstream
endobj

7 0 obj
<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>
endobj

xref
0 8
0000000000 65535 f 
0000000009 00000 n 
0000000058 00000 n 
0000000115 00000 n 
0000000234 00000 n 
0000000353 00000 n 
0000000915 00000 n 
0000001415 00000 n 

trailer
<< /Size 8 /Root 1 0 R >>
startxref
1494
%%EOF
"""


def create_sample_pdf(output_dir: str | Path = "data") -> Path:
    """Create a sample PDF file for testing."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    file_path = output_dir / "sample_report.pdf"
    file_path.write_bytes(PDF_CONTENT)

    print(f"Created sample PDF: {file_path}")
    print(f"  Size: {file_path.stat().st_size} bytes")
    return file_path


if __name__ == "__main__":
    create_sample_pdf()
