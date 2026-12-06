"""Clean up the HTML of the pages before the llmstxt plugin exports it to Markdown."""

import re


def preprocess(html: str, _output: str) -> str:
    # The tooltips of the API cross-references hold HTML, which Markdown link titles show as is
    html = re.sub(r'(<a\b[^>]*?)\s+title="[^"]*"', r'\1', html)
    # Formulas become code, where the export does not escape backslashes and underscores
    html = re.sub(
        r'<span class="arithmatex">\\\((.*?)\\\)</span>',
        r'<code>$\1$</code>',
        html,
        flags=re.DOTALL,
    )
    return re.sub(
        r'<div class="arithmatex">\s*\\\[(.*?)\\\]\s*</div>',
        r'<pre><code>$$\1$$</code></pre>',
        html,
        flags=re.DOTALL,
    )
