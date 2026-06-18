from pathlib import Path
from fpdf import FPDF

MARKDOWN_PATH = Path(__file__).resolve().parents[1] / "interim1_report.md"
PDF_PATH = Path(__file__).resolve().parents[1] / "interim1_report.pdf"
FIG_DIR = Path(__file__).resolve().parents[1] / "figures"
IMAGE_FILES = [
    "fraud_class_distribution.png",
    "creditcard_class_distribution.png",
    "fraud_purchase_value_distribution.png",
    "fraud_purchase_dayofweek.png",
    "fraud_top_countries.png",
]

class ReportPDF(FPDF):
    def header(self):
        if self.page_no() == 1:
            self.set_font("Arial", "B", 14)
            self.cell(0, 10, "Interim-1 Submission Report", ln=True, align="C")
            self.ln(4)

    def chapter_title(self, label: str, level: int = 2):
        sizes = {1: 16, 2: 14, 3: 12}
        self.set_font("Arial", "B", sizes.get(level, 12))
        self.multi_cell(0, 8, label)
        self.ln(1)

    def chapter_body(self, text: str, indent: int = 0):
        self.set_font("Arial", "", 11)
        for line in text.splitlines():
            line = line.rstrip()
            if line.startswith("- "):
                line = "  " * indent + "- " + line[2:]
            elif line.startswith("  - "):
                line = "  " * indent + "- " + line.strip()[2:]
            elif line.startswith("|"):
                line = line.replace("|", "|")
            elif line.startswith("## ") or line.startswith("### "):
                continue
            if not line:
                self.ln(4)
            else:
                self.multi_cell(0, 6, line)
        self.ln(2)

    def add_markdown(self, markdown: str):
        for line in markdown.splitlines():
            if line.startswith("# "):
                self.add_page()
                self.chapter_title(line[2:].strip(), level=1)
            elif line.startswith("## "):
                self.chapter_title(line[3:].strip(), level=2)
            elif line.startswith("### "):
                self.chapter_title(line[4:].strip(), level=3)
            elif line.startswith("- ") or line.startswith("  - ") or line.startswith("|") or line.strip().startswith("1."):
                self.chapter_body(line)
            else:
                if line.strip():
                    self.chapter_body(line)
                else:
                    self.ln(4)

pdf = ReportPDF()
pdf.set_auto_page_break(auto=True, margin=15)

with MARKDOWN_PATH.open("r", encoding="utf-8") as f:
    content = f.read()

pdf.add_page()
pdf.add_markdown(content)

pdf.add_page()
pdf.chapter_title("Supporting EDA Visuals", level=2)
for image_name in IMAGE_FILES:
    image_path = FIG_DIR / image_name
    if image_path.exists():
        pdf.set_font("Arial", "B", 11)
        pdf.cell(0, 6, image_name, ln=True)
        pdf.ln(2)
        pdf.image(str(image_path), w=170)
        pdf.ln(4)

pdf.output(str(PDF_PATH))
print(f"PDF generated at: {PDF_PATH}")
