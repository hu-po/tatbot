import os
import re
from pathlib import Path

project = "tatbot"
copyright = "2026, Hugo Ponte"
author = "Hugo Ponte"
# The newest release-notes entry names the version.
version = release = re.search(
    r"^## .*\bv(\d+\.\d+\.\d+)$", Path(__file__).with_name("release-notes.md").read_text(), re.M
).group(1)

extensions = [
    "myst_parser",
    "sphinx_copybutton",
    "sphinx.ext.intersphinx",
]

# Generate HTML anchors for headings up to level 4 so in-page links work
myst_heading_anchors = 4

exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# Furo theme configuration — unified Tatbot Mineral Slate (dark) & Print Paper (light)
html_theme = "furo"
html_favicon = "logos/favicon.svg"
html_static_path = ["_static", "logos"]
html_css_files = ["tatbot.css"]

html_theme_options = {
    "light_logo": "light.svg",
    "dark_logo": "dark.svg",
    "sidebar_hide_name": True,
    "light_css_variables": {
        "color-brand-primary": "#6534c7",
        "color-brand-content": "#6534c7",
        "color-background-primary": "#ffffff",
        "color-background-secondary": "#f8f7fc",
        "color-background-hover": "#f3f0fc",
        "color-background-border": "#ded6ed",
        "color-foreground-primary": "#191626",
        "color-foreground-secondary": "#554f66",
        "color-foreground-muted": "#554f66",
        "color-sidebar-background": "#faf9fd",
        "color-sidebar-brand-text": "#191626",
        "color-code-background": "#f3f0fc",
        "color-code-foreground": "#191626",
        "font-stack": "'Inter', system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif",
        "font-stack--headings": "'Manrope', 'Inter', system-ui, -apple-system, sans-serif",
        "font-stack--monospace": "'IBM Plex Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace",
    },
    "dark_css_variables": {
        "color-brand-primary": "#c7b4fb",
        "color-brand-content": "#c7b4fb",
        "color-background-primary": "#0c1016",
        "color-background-secondary": "#141a23",
        "color-background-hover": "#1c2431",
        "color-background-border": "rgba(226, 234, 248, 0.12)",
        "color-foreground-primary": "#f4f2ec",
        "color-foreground-secondary": "#dfe3ec",
        "color-foreground-muted": "#97a1b2",
        "color-sidebar-background": "#080b10",
        "color-sidebar-brand-text": "#f4f2ec",
        "color-code-background": "#141a23",
        "color-code-foreground": "#dfe3ec",
        "color-admonition-background": "#141a23",
    },
    "footer_icons": [
        {
            "name": "tatbot.ai",
            "url": "https://tatbot.ai/",
            "html": """
                <svg viewBox="0 0 36 36" fill="none" stroke="currentColor" stroke-width="1.8">
                    <circle cx="18" cy="18" r="6"/>
                    <circle cx="24" cy="18" r="6"/>
                    <circle cx="21" cy="23.196" r="6"/>
                    <circle cx="15" cy="23.196" r="6"/>
                    <circle cx="12" cy="18" r="6"/>
                    <circle cx="15" cy="12.804" r="6"/>
                    <circle cx="21" cy="12.804" r="6"/>
                </svg>
            """,
            "class": "",
        },
        {
            "name": "GitHub",
            "url": "https://github.com/hu-po/tatbot",
            "html": """
                <svg stroke="currentColor" fill="currentColor" stroke-width="0" viewBox="0 0 16 16">
                    <path fill-rule="evenodd" d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0 0 16 8c0-4.42-3.58-8-8-8z"></path>
                </svg>
            """,
            "class": "",
        },
    ],
}

# Copy button configuration
copybutton_prompt_text = r">>> |\.\.\. |\$ |In \[\d*\]: | {2,5}\.\.\.: | {5,8}: "
copybutton_prompt_is_regexp = True

# Public docs intentionally have no deployment-node substitutions. Internal
# topology and host labels live outside the Sphinx source tree.

# Intersphinx configuration for cross-project references
intersphinx_mapping = {
    "python": ("https://docs.python.org/3/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "sphinx": ("https://www.sphinx-doc.org/en/master/", None),
}

# Isolated builds consume the inventories fetched during environment setup.
if inventory_dir := os.environ.get("SPHINX_INVENTORY_DIR"):
    intersphinx_mapping = {
        name: (url, os.path.join(inventory_dir, name + ".inv"))
        for name, (url, _) in intersphinx_mapping.items()
    }
