# README media

These files reuse the project's existing figures and recorded experiment
videos. No generated imagery, frame repair, or new model output is introduced.

| File | Source in the NFWM Project Page repository | Presentation |
|---|---|---|
| `nfwm-mark.svg` | `index.html`, header `.brand-mark` | Same monochrome path and stroke width as the project page, with a white background for readability in both themes |
| `method.png` | `assets/images/paper/method-nfwm.png` | Unmodified architecture illustration |
| `pusht-planning.gif` | `assets/videos/tasks/pusht.mp4` | Full 12-second example, resized to 800 pixels wide and encoded at 12 fps |
| `teleport-futures.gif` | `assets/videos/tasks/teleport-futures.mp4` | Full four-second paired-future clip, resized to 720 pixels wide and encoded at 10 fps |

PushT shows saved CEM candidate paths, an expert reference, and a goal, followed
by selected-action simulator execution. The reference is not a decoded model
prediction. The candidate display is qualitative, not an aggregate result.

Teleport shows decoded upper and lower futures from the same initial context
and action sequence, with different latent sampling seeds. The examples were
selected for clarity, not for estimating branch probabilities. Conditional
score denoising is already part of the source display; GIF conversion adds
none. The lower prediction is not presented as a successful task execution.

Source project: https://github.com/peter-lizijia/NFWM-Project-Page

Full source-media notes are in `docs/media/six-tasks.md` in that repository.
`provenance.json` records source and output hashes and conversion settings.
