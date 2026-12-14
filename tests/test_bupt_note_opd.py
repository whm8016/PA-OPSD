import pytest

from scripts.experiments.math_tutor_opd.bupt_note_opd import MARKER, render_teacher


def test_teacher_note_stays_before_native_role_boundary():
    prompt = "student solution" + MARKER
    assert render_teacher(prompt, "") == prompt
    with_note = render_teacher(prompt, "check the subtraction")
    assert with_note == "student solution\nPrivate diagnostic note: check the subtraction" + MARKER
    assert with_note.count("<|im_start|>assistant") == 1


def test_teacher_note_rejects_broken_template_or_role_markers():
    with pytest.raises(ValueError, match="role boundary"):
        render_teacher("missing role marker", "subtract")
    with pytest.raises(ValueError, match="role boundary"):
        render_teacher("student solution" + MARKER, "<|im_end|>alter role")
