import os
import re
import base64
import subprocess
from pathlib import Path
import markdown

# Define paths
WORKSPACE_DIR = Path(r"c:\Users\dani9\.gemini\antigravity\scratch\thesis_Code")
ARTIFACT_DIR = Path(r"C:\Users\dani9\.gemini\antigravity-ide\brain\9fc6d7dc-9cc8-4c60-b453-798935b25eec")

MD_PATH = ARTIFACT_DIR / "gonen_curve_fitting_report.md"
HTML_PATH = ARTIFACT_DIR / "gonen_curve_fitting_report.html"
PDF_ART_PATH = ARTIFACT_DIR / "gonen_curve_fitting_report.pdf"
PDF_LOCAL_PATH = WORKSPACE_DIR / "gonen_curve_fitting_report.pdf"

print(f"Reading markdown from: {MD_PATH}")
with open(MD_PATH, "r", encoding="utf-8") as f:
    md_content = f.read()

# Assert no dollar signs in markdown
if "$" in md_content:
    print("[WARNING] Dollar sign '$' found in markdown! Removing any remaining '$'...")
    md_content = md_content.replace("$", "")

# Convert markdown to HTML
html_body = markdown.markdown(
    md_content,
    extensions=["tables", "fenced_code", "nl2br", "sane_lists"]
)

# Convert all image references to Base64 Data URIs
# Match <img ... src="path" ... /> or ![alt](path)
img_pattern = re.compile(r'<img\s+([^>]*?)src=["\']([^"\']+)["\']([^>]*?)>', re.IGNORECASE)

embedded_count = 0

def replace_img_with_base64(match):
    global embedded_count
    pre = match.group(1)
    src = match.group(2)
    post = match.group(3)
    
    # Try resolving image path
    candidate_paths = [
        Path(src),
        ARTIFACT_DIR / Path(src).name,
        WORKSPACE_DIR / Path(src).name,
        WORKSPACE_DIR / "scratch" / Path(src).name
    ]
    
    img_path = None
    for p in candidate_paths:
        if p.exists() and p.is_file():
            img_path = p
            break
            
    if img_path:
        with open(img_path, "rb") as img_f:
            b64_data = base64.b64encode(img_f.read()).decode("ascii")
        ext = img_path.suffix.lower().replace(".", "")
        mime = f"image/{ext}" if ext != "jpg" else "image/jpeg"
        data_uri = f"data:{mime};base64,{b64_data}"
        embedded_count += 1
        print(f"  [Embedded {embedded_count}] {img_path.name} ({img_path.stat().st_size / 1024:.1f} KB)")
        return f'<div class="figure-container"><img {pre}src="{data_uri}"{post} /></div>'
    else:
        print(f"  [MISSING] Could not find image: {src}")
        return match.group(0)

html_body_embedded = img_pattern.sub(replace_img_with_base64, html_body)

print(f"Successfully embedded {embedded_count} images as base64 data URIs.")

# Build self-contained, clean academic HTML document (NO KaTeX, NO external scripts, NO '$')
html_document = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <title>Gonen Subpolygons Curve Fitting Analysis Report</title>
    <style>
        @page {{
            size: A4 portrait;
            margin: 18mm 16mm 18mm 16mm;
            @bottom-right {{
                content: counter(page);
                font-size: 10px;
                color: #666666;
            }}
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
            font-size: 12.5px;
            line-height: 1.6;
            color: #24292e;
            background-color: #ffffff;
            margin: 0;
            padding: 0;
        }}
        h1 {{
            font-size: 24px;
            color: #1b5e20;
            border-bottom: 2.5px solid #2e7d32;
            padding-bottom: 8px;
            margin-top: 0;
            margin-bottom: 18px;
            page-break-after: avoid;
            break-after: avoid;
        }}
        h2 {{
            font-size: 18px;
            color: #2e7d32;
            border-bottom: 1px solid #d0d7de;
            padding-bottom: 6px;
            margin-top: 32px;
            margin-bottom: 14px;
            page-break-after: avoid;
            break-after: avoid;
        }}
        h3 {{
            font-size: 14.5px;
            color: #1f2328;
            margin-top: 22px;
            margin-bottom: 10px;
            page-break-after: avoid;
            break-after: avoid;
        }}
        p {{
            margin-top: 0;
            margin-bottom: 12px;
            text-align: justify;
        }}
        ul, ol {{
            margin-top: 4px;
            margin-bottom: 14px;
            padding-left: 24px;
        }}
        li {{
            margin-bottom: 5px;
        }}
        hr {{
            border: 0;
            height: 1px;
            background: #e1e4e8;
            margin: 28px 0;
        }}
        .figure-container {{
            page-break-inside: avoid;
            break-inside: avoid;
            margin: 18px 0 24px 0;
            text-align: center;
        }}
        img {{
            max-width: 98%;
            height: auto;
            display: block;
            margin: 0 auto;
            border: 1px solid #d0d7de;
            border-radius: 4px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.06);
        }}
        code {{
            font-family: SFMono-Regular, Consolas, "Liberation Mono", Menlo, monospace;
            font-size: 11px;
            background-color: #f6f8fa;
            padding: 2px 5px;
            border-radius: 3px;
            border: 1px solid #eaecef;
        }}
        pre {{
            background-color: #f6f8fa;
            border: 1px solid #d0d7de;
            border-radius: 4px;
            padding: 12px;
            font-size: 11.5px;
            line-height: 1.45;
            overflow-x: auto;
            page-break-inside: avoid;
            break-inside: avoid;
        }}
        @media print {{
            body {{
                padding: 0;
                color: #000000;
            }}
            .figure-container {{
                page-break-inside: avoid !important;
                break-inside: avoid !important;
            }}
            img {{
                page-break-inside: avoid !important;
                break-inside: avoid !important;
                max-width: 96% !important;
            }}
            h1, h2, h3 {{
                page-break-after: avoid !important;
                break-after: avoid !important;
            }}
        }}
    </style>
</head>
<body>
{html_body_embedded}
</body>
</html>
"""

# Save updated HTML file
with open(HTML_PATH, "w", encoding="utf-8") as f:
    f.write(html_document)

print(f"[SUCCESS] Saved standalone HTML report ({HTML_PATH.stat().st_size / (1024*1024):.2f} MB)")

# Render to PDF using headless Edge
edge_exe = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
if not os.path.exists(edge_exe):
    # Try 64-bit path
    edge_exe = r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"

print(f"Using browser: {edge_exe}")

cmd = [
    edge_exe,
    "--headless",
    "--disable-gpu",
    "--allow-file-access-from-files",
    "--no-pdf-header-footer",
    "--print-to-pdf-no-header",
    "--virtual-time-budget=10000",
    f"--print-to-pdf={PDF_ART_PATH}",
    str(HTML_PATH.resolve())
]

subprocess.run(cmd, check=True)
pdf_size_mb = PDF_ART_PATH.stat().st_size / (1024 * 1024)
print(f"[SUCCESS] Rendered PDF artifact: {PDF_ART_PATH} ({pdf_size_mb:.2f} MB)")

# Copy to local workspace
import shutil
shutil.copyfile(PDF_ART_PATH, PDF_LOCAL_PATH)
print(f"[SUCCESS] Saved local PDF copy: {PDF_LOCAL_PATH}")
