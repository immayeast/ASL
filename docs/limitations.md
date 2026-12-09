# Limitations and future work

## What this system is not

- **Not an ASL translator.** It recognizes one isolated sign at a time from a fixed 15-sign vocabulary. ASL is a
  full language with its own grammar, use of space, facial grammar (non-manual markers), classifiers,
  fingerspelling and regional variation; none of that is modelled.
- **Not for high-stakes use.** Do not use it for medical, legal, emergency or any situation where a wrong word
  matters. Use a qualified human interpreter.
- **Not built with Deaf signers yet.** The vocabulary, hints and UI were not designed or validated with Deaf
  community members. Any real deployment needs that involvement first.

## Recognition

- **No pretrained ASL weights ship with the project.** The landmark classifier must be trained, either on the
  Teach page (a few clips per sign, ideally from several people) or from a dataset such as ASL Citizen
  (`scripts/prepare_dataset.py`, which you download yourself under its license). Until then only demo mode and
  the MediaPipe gesture recognizer (which maps a single gesture, I LOVE YOU) are available.
- **Hand and body landmarks only.** Facial expression, mouth morphemes and gaze are ignored, so signs that differ
  mainly in non-manual features cannot be told apart.
- **Small models, few signers.** A classifier trained on a handful of people will not generalize to new signers,
  skin tones, lighting, camera angles or signing speed. The held-out report uses a signer-independent split
  whenever two or more signers are present; with one signer, the numbers are optimistic.
- **Look-alike signs stay hard.** In the synthetic benchmark the agent cannot fix blends of two similar signs: the
  classifier is confidently wrong and the agent accepts. More evidence of the same kind does not help when the
  model itself is wrong.
- **Images** only work for static handshapes (I LOVE YOU in the default vocabulary). Motion signs need video.
- **Calibration** is temperature scaling fitted on out-of-fold predictions. It is only as good as the data, and
  scores are shown as probabilities only when the model is calibrated.

## Agent

- The agent improves reliability by spending more computation, asking, or declining. That lowers coverage: in
  the synthetic run it accepted 80% of inputs versus 96% for the baseline, in exchange for fewer wrong answers
  (10% versus 27% incorrect accepts).
- The rule planner is a fixed policy. The LLM planner can choose differently, but is bounded by the same permitted
  actions and acceptance policy, so it cannot accept what the policy rejects. It adds latency and cost, and was
  tested with mocked providers only in this repository (no live key was available).
- Novelty detection is a nearest-neighbour heuristic, not a guarantee that out-of-vocabulary signs are caught.

## Live translation

- Sign boundaries come from movement and pauses, not from a model of signing. A long segment is split in two at its
  slowest point when the halves read as two different signs more confidently than the whole, which catches some
  back-to-back signs (both signs of a joined WLASL pair: 36%, against 74% for a sign on its own) but also splits
  about one single sign in ten. Signs with a short pause or hold between them are still read best.
- Eyebrow questions (raised: yes/no, lowered: wh-) are measured against the signer's usual brows in the same call,
  from face landmarks only while the hands are up. The thresholds were set on synthetic faces, not on Deaf signers;
  surprise or concentration can look like a question.
- The fingerspelling reader is trained on Kaggle's phone-camera landmarks at 30 frames per second; the app sends
  about 12, so fast spelling loses letters. Its validation error rate (CER) is printed by the trainer.
  Transition movements between signs are part of each live segment, so a classifier trained only on tightly trimmed
  clips can do worse live than on uploads. Training on the Teach page records the same kind of movement and avoids
  most of that gap.
- The segmentation thresholds were tuned on synthetic streams and on one real clip of resting hands, not on Deaf
  signers. They will need tuning with real signing.
- The LLM sentence can still word things in a way the signer did not mean. The glosses it was built from are always
  shown next to it, and signs it picked from context are flagged.
- Frames go to the ASL Conversation Agent server (not a third party). On a slow CPU fewer frames per second are processed, which
  lowers accuracy for fast signs.

## Pretrained sign model

- It knows 250 signs, chosen for a children's vocabulary app (many animals, toys and household words), and is right
  about three times in four on new signers in its author's evaluation; on WLASL videos it was not trained on, 55%.
  Through this app's own live path on 124 WLASL clips it scored 46% top-1 / 69% top-5 on whole clips and 43% top-1
  when the online segmenter has to find the sign ([evaluation/results/wlasl-sign-model.md](../evaluation/results/wlasl-sign-model.md)).
  Fingerspelling, names and numbers are not recognized.
- Its scores are not calibrated on this app's own data. The agent treats them as evidence, not truth.
- Uploads (the Interpret page) do not compute lip points, which the model was trained with; it copes (lip points
  were dropped during its training augmentation) but is much less accurate there: 26% top-1 on the same clips.

## Our own sign model

- Trained on ASL Citizen, it scored 83% top-1 and 95% top-5 over 366 signs on 11 signers it never saw, against 59% /
  77% for the published model on the same clips ([evaluation/results/asl-citizen-body-model.md](../evaluation/results/asl-citizen-body-model.md)).
  Those are isolated, centred webcam clips; continuous signing in a live conversation has not been measured yet.
- The live segmenter's settings were tuned on WLASL clips; continuous webcam signing may need different pauses.
- Learning from corrections adjusts candidate scores right away, but the model itself only improves after
  retraining with the saved clips. A handful of fixes per sign is not enough to learn a brand-new sign well.

## Conversation

- The agent understands only what the recognizer can read: a small vocabulary of isolated signs, with pauses.
  The LLM fills in grammar from telegraphic glosses, so its reading can be wrong; the glosses behind each turn
  are shown in the chat panel.
- ASL replies are a gloss of vocabulary signs plus fingerspelling. They are not fluent ASL: no grammar from space,
  facial expression or movement modulation, and the reference recordings show hands and arms only. A sign without
  a reference recording is shown as text, not signed. Fingerspelling shows letters, not handshapes.
- Conversation memory lasts for one call and is not stored.
- With no LLM the replies come from a small phrase table and are generic.

## Evaluation

- The included numbers come from a **synthetic landmark benchmark** (procedural, non-linguistic prototypes). They
  test the harness and policy under controlled perturbations and say nothing about real-world ASL accuracy.
- A real evaluation needs held-out clips from signers not in training:
  `evaluation/agent_eval.py --videos heldout.csv`.

## Engineering

- SQLite and in-process background threads suit one machine and a few users, not a multi-user deployment.
- No authentication. Anyone who can reach the server can see its history. Run it locally or behind auth.
- The Docker setup is provided but its images were not built in the development sandbox (no package registry
  access from inside the build); the local setup was tested end to end.

## Future work

1. Train and evaluate on ASL Citizen or WLASL with a signer-independent split, and report per-sign confusion.
2. Add face and mouth landmarks, and a temporal model (GRU or transformer) over the landmark sequence.
3. Co-design the vocabulary, feedback flow and clarification UX with Deaf signers and interpreters.
4. Continuous signing: a learned sign-boundary model (instead of the pause heuristic in live mode) and a sequence
   model over glosses.
5. Active learning: corrections already become training clips; next is retraining in the background and
   measuring how much a signer's own clips help.
6. Compare rule and LLM planners on the same benchmark, including cost and latency.
