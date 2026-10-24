"""Regression test for the marker-color/object-color confound found and
fixed in scripts/sam3_grounded_vlm_baseline.py (see reports/go_no_go.md
Follow-up 11): the original mark color (255,0,0) collided with the scene's
own "red" object color and caused spurious model failures independent of
whether the marks were otherwise correct. MARK_COLOR must never equal any
color in the scene palette.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ads.scene_graph.generator import COLOR_RGB
from scripts.sam3_grounded_vlm_baseline import MARK_COLOR


def test_mark_color_does_not_collide_with_scene_palette():
    palette = set(COLOR_RGB.values())
    assert MARK_COLOR not in palette, (
        f"MARK_COLOR {MARK_COLOR} collides with a scene palette color {palette} -- "
        "this exact bug caused spurious VLM failures in session 1 (see go_no_go.md Follow-up 11)"
    )


def test_mark_color_does_not_collide_with_known_custom_decoy_colors():
    # the two custom decoy RGBs used throughout the ambiguity/grounding sweeps
    custom = {(220, 190, 30), (225, 225, 220)}
    assert MARK_COLOR not in custom
