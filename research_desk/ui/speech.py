"""Read-aloud widget: browser text-to-speech, no API key, nothing leaves the browser.

The HTML template is fixed. The only variable content (the explanation and the
labels) is inserted as JSON string literals inside the script, with ``<``,
``>`` and ``&`` escaped, so no text can close the ``<script>`` block or inject
markup. It is written into the page with ``textContent``, never ``innerHTML``.
"""

from __future__ import annotations

import json
import re
from string import Template

LABELS = {
    "en": {
        "play": "🔊 Listen",
        "play_aria": "Read the explanation aloud",
        "stop": "⏹ Stop",
        "stop_aria": "Stop reading aloud",
        "reading": "Reading aloud…",
        "stopped": "Stopped.",
        "done": "Finished reading.",
        "unsupported": "This browser cannot read text aloud.",
        "frame": "Read-aloud controls for the explanation",
    },
    "hi": {
        "play": "🔊 सुनिए",
        "play_aria": "व्याख्या सुनिए",
        "stop": "⏹ रोकिए",
        "stop_aria": "पढ़ना रोकिए",
        "reading": "पढ़ा जा रहा है…",
        "stopped": "रोक दिया गया।",
        "done": "पढ़ना पूरा हुआ।",
        "unsupported": "यह ब्राउज़र पढ़कर नहीं सुना सकता।",
        "frame": "व्याख्या सुनने के बटन",
    },
}

_TEMPLATE = Template(
    """<!doctype html>
<html lang="$html_lang"><head><meta charset="utf-8"><style>
body{margin:0;font-family:system-ui,sans-serif}
button{padding:6px 14px;margin:2px 6px 2px 0;border-radius:8px;border:1px solid #555;background:#fff;color:#111;
cursor:pointer;font-size:15px;min-height:36px}
button:focus-visible{outline:3px solid #0072B2;outline-offset:2px}
button:disabled{opacity:.5;cursor:not-allowed}
#status{font-size:13px;color:#111;background:#fff;border-radius:6px;padding:3px 8px;margin-left:2px}
#status:empty{display:none}
</style></head><body>
<button type="button" id="play"></button><button type="button" id="stop"></button>
<span id="status" role="status" aria-live="polite"></span>
<script>
const L = $labels;
const text = $text;
const play = document.getElementById("play"), stop = document.getElementById("stop"), status = document.getElementById("status");
play.textContent = L.play; play.setAttribute("aria-label", L.play_aria);
stop.textContent = L.stop; stop.setAttribute("aria-label", L.stop_aria);
const synth = window.speechSynthesis;
if (!synth || typeof SpeechSynthesisUtterance === "undefined") {
  play.disabled = true; stop.disabled = true; status.textContent = L.unsupported;
} else {
  play.addEventListener("click", () => {
    const u = new SpeechSynthesisUtterance(text);
    u.lang = "$voice_lang"; u.rate = 0.95;
    u.onend = () => { status.textContent = L.done; };
    synth.cancel(); synth.speak(u); status.textContent = L.reading;
  });
  stop.addEventListener("click", () => { synth.cancel(); status.textContent = L.stopped; });
}
</script></body></html>"""
)


def js_string(value: object) -> str:
    """JSON literal that is safe to place inside an inline ``<script>`` block."""
    return json.dumps(value, ensure_ascii=False).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def speakable(text: str) -> str:
    """Markdown explanation reduced to plain text for speech."""
    return re.sub(r"[*_#>`]", "", text).replace("⚠️", "").strip()


def speech_widget_html(text: str, lang: str) -> str:
    """Complete HTML document for the read-aloud buttons (Hindi or English voice)."""
    lang = "hi" if lang == "hi" else "en"
    return _TEMPLATE.substitute(
        html_lang=lang,
        voice_lang="hi-IN" if lang == "hi" else "en-IN",
        labels=js_string(LABELS[lang]),
        text=js_string(speakable(text)),
    )
