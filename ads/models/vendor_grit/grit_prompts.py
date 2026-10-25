# Verbatim from UCSB-AI/GRIT (MIT): README.md "Inference" snippet / gradio_qwen.py (prompt suffix, bbox regex, generation settings).
import re
PROMPT_SUFFIX = (
    " First, think between <think> and </think> while output necessary "
    "coordinates needed to answer the question in JSON with key 'bbox_2d'. "
    "Then, based on the thinking contents and coordinates, rethink between "
    "<rethink> </rethink> and then answer the question after <answer>.\n"
)
BBOX_REGEX = re.compile(r"\b\d+,\s*\d+,\s*\d+,\s*\d+\b")
MIN_PIXELS = 128 * 28 * 28   # gradio_qwen.py
MAX_PIXELS = 512 * 28 * 28   # gradio_qwen.py
MAX_NEW_TOKENS = 1024
