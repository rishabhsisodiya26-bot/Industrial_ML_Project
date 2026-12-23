"""Create a SYNTHETIC sample PDF for software tests. Not a real manual, not engineering advice."""
import sys
from pathlib import Path

import pymupdf as fitz

PAGES = [
    "SYNTHETIC SAMPLE DOCUMENT - written for software testing only\n\n1. SCOPE\n"
    "This sample describes inspection of a two-stage screw air compressor.\n"
    "It exists so that parsing, chunking and retrieval can be tested.",
    "2. BEARING WEAR\n"
    "Rising vibration at the drive end bearing together with a bearing temperature\n"
    "increase of more than 15 C above baseline may indicate bearing wear.\n"
    "Recommended inspection: check lubrication level, inspect the bearing housing for\n"
    "metallic debris and compare the vibration spectrum with the last baseline.",
    "3. COOLING WATER PUMP\n"
    "A drop in water flow with a rising water outlet temperature may indicate pump\n"
    "impeller wear or a blocked radiator.\n"
    "Recommended inspection: check the radiator for fouling and measure pump power draw.",
]


def build(path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    for text in PAGES:
        doc.new_page().insert_text((50, 70), text, fontsize=11)
    doc.save(path)
    doc.close()
    return path


if __name__ == "__main__":
    print(build(sys.argv[1] if len(sys.argv) > 1 else "data/raw/SYNTHETIC_sample_compressor_manual.pdf"))
