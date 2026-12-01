"""Deterministic training task routing; family labels never certify edit quality."""
import re

def edit_family(task):
    text = task.get('instruction', '').lower()
    scientific = task.get('dataset') in ('sciforma', 'maskedit_en')
    graphic = scientific and re.search(r'\b(arrow|label|legend|text|title|heading|font|axis|axes|line|rectangle|circle|grid|panel)\b', text)
    if re.search(r'\b(replace|swap|transform)\b',text) and not graphic:
        return 'object_synthesis'
    if re.search(r'\bchange .+ for\b',text) and not graphic:
        return 'object_synthesis'
    # Recognize content replacement before cheap color words in the same request.
    if re.search(r'\b(replace|swap|transform|turn .+ into|change .+ (?:to|into|for))\b', text):
        if not (scientific and re.search(r'\b(arrow|label|legend|text|title|heading|font|axis|axes|line|rectangle|circle|color|colour)\b', text)):
            if not re.search(r'\b(color|colour|red|blue|green|yellow|purple|orange|black|white|pink|gray|grey|brown)\b', text):
                return 'object_synthesis'
    if re.search(r'\b(add|insert|draw|generate)\b', text) and not (scientific and re.search(r'\b(arrow|line|label|text|circle|rectangle|legend|title)\b', text)):
        return 'object_synthesis'
    if re.search(r'\b(remove|delete|erase)\b', text):
        return 'graphic_layout' if scientific else 'object_removal'
    if re.search(r'\b(?:change|make|turn)\b.+\b(?:red|blue|green|yellow|purple|orange|black|white|pink|gray|grey|brown)\b',text):
        return 'photometric'
    if re.search(r'\b(brighten|darken|brightness|contrast|saturation|saturate|desaturate|blur|sharpen|recolor|recolour|tint|color|colour)\b', text):
        return 'photometric'
    if scientific and re.search(r'\b(arrow|label|legend|text|title|heading|font|axis|axes|line|rectangle|circle|grid|panel)\b', text):
        return 'graphic_layout'
    return 'unclassified'
