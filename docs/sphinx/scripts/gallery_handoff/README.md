# infinfer -> HeT-AI-Gallery case handoff

This directory carries gallery-ready case Markdown in the `HeT-AI-Gallery` case schema:

- copy `cases/*.md` to `HeT-AI-Gallery/content/cases/infinfer/`
- add an `infinfer` card to `HeT-AI-Gallery/config/gallery.json` (project id `infinfer`)
- copy cover assets from `docs/images/ALL_*` as listed below into
  `HeT-AI-Gallery/assets/cases/`
- run `python3 scripts/build_gallery_manifest.py --mode preview` in `HeT-AI-Gallery`
- run `python3 docs/sphinx/scripts/gallery_handoff/validate.py --check` here before handoff

| Case | Source page | Cover source |
|---|---|---|
| `digit-recognizer.md` | `docs/infinfer/showcase/digit-recognizer.html` | `docs/images/ALL_digit_recognizer.gif` -> `assets/cases/digit-recognizer.gif` |
| `adaptive-control.md` | `docs/infinfer/showcase/adaptive-pid.html` | `docs/images/ALL_adaptive_control.png` -> `assets/cases/adaptive-control.png` |
| `real-time-audio.md` | `docs/infinfer/showcase/real-time-audio.html` | `docs/images/ALL_audio_timeline.png` -> `assets/cases/real-time-audio.png` |
| `mcu-decoder.md` | `docs/infinfer/showcase/mcu-decoder.html` | `docs/images/ALL_mcu_llm_tokens.gif` -> `assets/cases/mcu-decoder.gif` |
| `vision-detector.md` | `docs/infinfer/showcase/vision-detector.html` | `docs/images/ALL_detector_boxes.png` -> `assets/cases/vision-detector.png` |

The public case is a five-section story (scene, problem, approach, result, boundary). The Sphinx page keeps
the full proof, matrices, commands and evidence links; numbers repeated here must exist on the source
page so the gallery and the docs cannot drift.
