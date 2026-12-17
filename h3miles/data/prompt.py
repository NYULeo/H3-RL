"""The prompt: name every reference role with the label H3's presentation gives it.

H3 numbers image references ``<Picture i>`` and video references ``<Video k>`` in the order the conditions are
listed. Saying which pictures are the scene, which the object and what the render is for is the cheapest defence
against texture crosstalk and white-model leakage.
"""

from __future__ import annotations

ROLES = ("scene", "object", "panorama", "white_model")

DEFAULT_ROLE_SENTENCES = {
    "scene": "{labels} {verb} the scene from different viewpoints.",
    "object": "{labels} {verb} the manipulated object from different viewpoints.",
    "panorama": "{labels} is a 360-degree panorama of the scene.",
    "white_model": (
        "{labels} is an untextured render that fixes the geometry, the object pose and the camera of every frame: "
        "follow it exactly, but render the real materials, textures and lighting shown in the pictures, never the "
        "gray untextured surfaces."
    ),
}


def build_prompt(
    roles: list[str],
    kinds: list[str],
    caption: str,
    role_sentences: dict[str, str] | None = None,
    order: tuple[str, ...] = ROLES,
) -> str:
    """``roles`` / ``kinds`` describe the conditions in order (kind: image | video)."""
    sentences_for = role_sentences or DEFAULT_ROLE_SENTENCES
    labels: dict[str, list[str]] = {r: [] for r in ROLES}
    counters = {"image": 0, "video": 0}
    for role, kind in zip(roles, kinds, strict=True):
        counters[kind] += 1
        labels[role].append(f"<{'Picture' if kind == 'image' else 'Video'} {counters[kind]}>")
    sentences = []
    for role in order:
        names = labels.get(role) or []
        if not names or role not in sentences_for:
            continue
        joined = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
        sentences.append(sentences_for[role].format(labels=joined, verb="shows" if len(names) == 1 else "show"))
    return " ".join([*sentences, caption]).strip()
