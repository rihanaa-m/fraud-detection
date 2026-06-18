from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
from reportlab.lib.enums import TA_LEFT
from reportlab.lib import colors

# Read the markdown report
report_path = Path(__file__).resolve().parents[1] / "FINAL_REPORT.md"
output_path = Path(__file__).resolve().parents[1] / "FINAL_REPORT.pdf"
fig_dir = Path(__file__).resolve().parents[1] / "figures"

with open(report_path, "r", encoding="utf-8") as f:
    lines = f.readlines()

# Create PDF
doc = SimpleDocTemplate(str(output_path), pagesize=letter, rightMargin=0.5*inch, leftMargin=0.5*inch, 
                        topMargin=0.75*inch, bottomMargin=0.75*inch)
styles = getSampleStyleSheet()

# Define custom styles
title_style = ParagraphStyle(
    'CustomTitle',
    parent=styles['Heading1'],
    fontSize=18,
    textColor='#1f77b4',
    spaceAfter=12,
    spaceBefore=6,
    alignment=TA_LEFT
)

heading2_style = ParagraphStyle(
    'CustomHeading2',
    parent=styles['Heading2'],
    fontSize=14,
    textColor='#2ca02c',
    spaceAfter=8,
    spaceBefore=6,
    alignment=TA_LEFT
)

heading3_style = ParagraphStyle(
    'CustomHeading3',
    parent=styles['Heading3'],
    fontSize=12,
    textColor='#d62728',
    spaceAfter=6,
    spaceBefore=4,
    alignment=TA_LEFT
)

bullet_style = ParagraphStyle(
    'BulletStyle',
    parent=styles['Normal'],
    fontSize=10,
    leftIndent=20,
    spaceAfter=4
)

normal_style = ParagraphStyle(
    'NormalStyle',
    parent=styles['Normal'],
    fontSize=10,
    spaceAfter=6,
    alignment=TA_LEFT
)

# Build story
story = []
in_table = False
table_data = []

for line in lines:
    stripped = line.rstrip()
    
    if stripped.startswith("# "):
        text = stripped[2:].strip()
        story.append(Paragraph(text, title_style))
        story.append(Spacer(1, 0.1*inch))
    elif stripped.startswith("## "):
        text = stripped[3:].strip()
        story.append(Paragraph(text, heading2_style))
        story.append(Spacer(1, 0.05*inch))
    elif stripped.startswith("### "):
        text = stripped[4:].strip()
        story.append(Paragraph(text, heading3_style))
        story.append(Spacer(1, 0.05*inch))
    elif stripped.startswith("#### "):
        text = stripped[5:].strip()
        story.append(Paragraph(text, heading3_style))
        story.append(Spacer(1, 0.05*inch))
    elif stripped.startswith("|"):
        # Table handling
        if not in_table:
            in_table = True
            table_data = []
        cells = [cell.strip() for cell in stripped.split("|")[1:-1]]
        if cells:
            table_data.append(cells)
    elif in_table and not stripped.startswith("|"):
        # End of table
        if table_data:
            t = Table(table_data)
            t.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 10),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ]))
            story.append(t)
            story.append(Spacer(1, 0.1*inch))
        in_table = False
        table_data = []
        # Process the current line
        if stripped.startswith("- "):
            text = stripped[2:].strip()
            story.append(Paragraph(text, bullet_style))
        elif stripped.strip() == "":
            story.append(Spacer(1, 0.05*inch))
        else:
            if stripped:
                story.append(Paragraph(stripped, normal_style))
    elif stripped.startswith("- "):
        text = stripped[2:].strip()
        story.append(Paragraph(text, bullet_style))
    elif stripped.startswith("!["):
        # Image handling
        try:
            img_start = stripped.find("(") + 1
            img_end = stripped.find(")")
            if img_start > 0 and img_end > img_start:
                img_path = stripped[img_start:img_end]
                img_name = Path(img_path).name
                full_img_path = fig_dir / img_name
                if full_img_path.exists():
                    img = Image(str(full_img_path), width=6*inch, height=4*inch)
                    story.append(img)
                    story.append(Spacer(1, 0.1*inch))
        except:
            pass
    elif stripped.strip() == "":
        story.append(Spacer(1, 0.05*inch))
    else:
        if stripped:
            # Handle bold text - properly replace **text** with <b>text</b>
            text = stripped
            import re
            text = re.sub(r'\*\*(.*?)\*\*', r'<b>\1</b>', text)
            story.append(Paragraph(text, normal_style))

# Handle table at end of file
if in_table and table_data:
    t = Table(table_data)
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 10),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
    ]))
    story.append(t)

# Generate PDF
doc.build(story)
print(f"PDF generated: {output_path}")
