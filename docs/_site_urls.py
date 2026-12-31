"""Keep Quarto's sitemap, navigation, and Open Graph URLs in sync with its canonical tags."""
import os
import re
from pathlib import Path
from xml.etree import ElementTree as ET

output = Path(os.environ.get("QUARTO_PROJECT_OUTPUT_DIR", "_site"))
sitemap = output / "sitemap.xml"
namespace = "http://www.sitemaps.org/schemas/sitemap/0.9"
ET.register_namespace("", namespace)
tree = ET.parse(sitemap)
root = tree.getroot()

# Quarto writes index.html in the sitemap but uses the directory in the canonical.
# Incremental renders can contain both spellings, so keep the newest entry.
entries = {}
for entry in list(root):
    loc = entry.find(f"{{{namespace}}}loc")
    if loc.text.endswith("/index.html"):
        loc.text = loc.text.removesuffix("index.html")
    if loc.text in entries:
        root.remove(entries[loc.text])
    entries[loc.text] = entry

for page in output.rglob("*.html"):
    html = page.read_text(encoding="utf-8")
    head, end, body = html.partition("</head>")
    canonical = re.findall(r'<link rel="canonical" href="([^"]+)">', head)
    if not end or len(canonical) != 1 or canonical[0] not in entries:
        raise ValueError(f"{page} needs one canonical URL matching the sitemap")
    social = f'<meta property="og:url" content="{canonical[0]}">'
    if 'property="og:url"' not in head:
        head += social + "\n"
    elif social not in head:
        raise ValueError(f"Conflicting og:url in {page}")

    # Change only relative links to local directory indexes.
    body = re.sub(r'(<a\b[^>]*\bhref="\.\.?/[^"?#:]*?)index\.html"', r'\1"', body)
    result = head + end + body
    if result != html:
        page.write_text(result, encoding="utf-8")

tree.write(sitemap, encoding="utf-8", xml_declaration=True)
