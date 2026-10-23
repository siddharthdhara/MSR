"""Property/unit tests for the pilot scene generator (TASK_LIST.md 1.1, 3.2)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ads.scene_graph.generator import make_base_scene, insert_decoy, render, image_sha256


def test_additive_edit_preserves_original_objects():
    base = make_base_scene(seed=0)
    edited = insert_decoy(base, shape="circle", color="yellow", cx=450, cy=450, size=8, new_scene_id="e1")
    base_ids = {o.obj_id for o in base.objects}
    edited_ids = {o.obj_id for o in edited.objects}
    assert base_ids <= edited_ids
    assert len(edited.objects) == len(base.objects) + 1
    assert edited.parent_scene_id == base.scene_id


def test_additive_edit_preserves_existing_pixels_outside_decoy_region():
    base = make_base_scene(seed=0)
    base_img = render(base)
    edited = insert_decoy(base, shape="circle", color="yellow", cx=450, cy=450, size=8, new_scene_id="e2")
    edited_img = render(edited)
    # Region far from the decoy (top-left 64x64, no base objects there either) must be byte-identical.
    crop_a = base_img.crop((0, 0, 64, 64)).tobytes()
    crop_b = edited_img.crop((0, 0, 64, 64)).tobytes()
    assert crop_a == crop_b


def test_identical_scenes_hash_identically():
    a = make_base_scene(seed=0)
    b = make_base_scene(seed=0)
    assert a.content_hash() == b.content_hash()


def test_different_decoy_changes_content_hash():
    base = make_base_scene(seed=0)
    e1 = insert_decoy(base, shape="circle", color="yellow", cx=450, cy=450, size=8, new_scene_id="x1")
    e2 = insert_decoy(base, shape="circle", color="yellow", cx=450, cy=450, size=16, new_scene_id="x2")
    assert e1.content_hash() != base.content_hash()
    assert e1.content_hash() != e2.content_hash()


def test_image_hash_changes_with_visible_decoy():
    base = make_base_scene(seed=0)
    base_img = render(base)
    edited = insert_decoy(base, shape="circle", color="yellow", cx=450, cy=450, size=8, new_scene_id="e3")
    edited_img = render(edited)
    assert image_sha256(base_img) != image_sha256(edited_img)
