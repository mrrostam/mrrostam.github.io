#!/usr/bin/env python3
"""Spell-check prose and format Python code blocks in markdown files."""
import re, subprocess, sys, tempfile

def format_python_blocks(text):
    def fmt(m):
        code = m.group(1)
        try:
            with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
                f.write(code)
                f.flush()
                subprocess.run(['black', '--quiet', f.name], check=True)
                return f"```python\n{open(f.name).read().rstrip()}\n```"
        except Exception:
            return m.group(0)
    return re.sub(r'```python\n(.*?)```', fmt, text, flags=re.DOTALL)

def spell_check(text):
    # Strip code blocks and frontmatter before checking
    clean = re.sub(r'```.*?```', '', text, flags=re.DOTALL)
    clean = re.sub(r'^---.*?---', '', clean, count=1, flags=re.DOTALL)
    clean = re.sub(r'\[([^\]]*)\]\([^\)]*\)', r'\1', clean)  # links
    clean = re.sub(r'[`*_#\[\]{}()|>~]', ' ', clean)  # markdown syntax
    clean = re.sub(r'\$.*?\$', '', clean)  # inline math
    clean = re.sub(r'!\[.*?\]', '', clean)  # image refs
    clean = re.sub(r'\{%.*?%\}', '', clean)  # hexo tags

    result = subprocess.run(
        ['aspell', 'list', '--lang=en', '--mode=none'],
        input=clean, capture_output=True, text=True
    )
    words = sorted(set(result.stdout.strip().split('\n'))) if result.stdout.strip() else []
    return words

if __name__ == '__main__':
    for path in sys.argv[1:]:
        text = open(path).read()

        # Format Python
        formatted = format_python_blocks(text)
        if formatted != text:
            open(path, 'w').write(formatted)
            print(f"  Formatted Python blocks in {path}")
        else:
            print(f"  Python blocks OK in {path}")

        # Spell check
        misspelled = spell_check(formatted)
        if misspelled:
            print(f"  Possible misspellings: {', '.join(misspelled)}")
        else:
            print(f"  No spelling issues found")
