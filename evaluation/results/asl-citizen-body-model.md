# Our own sign model on ASL Citizen

Trained with `scripts/train_sign_model.py` (default `--arch body`: both hands, upper body and face measured from
the shoulders, trained from scratch with distillation from the published model) on landmark clips extracted with
`scripts/extract_sign_clips.py` from [ASL Citizen](https://www.microsoft.com/en-us/download/details.aspx?id=105253).
Run on Kikki's Mac on 2026-10-16. Clips: 6,548 train, 1,682 validation and 5,490 test, covering 366 signs. Test
signers are kept out of training by ASL Citizen's own split.

| Test split: 11 signers the model never trained on | Top-1 | Top-5 | Clips |
|---|---|---|---|
| Ours, all its 366 signs | 83% | 95% | 5,469 |
| Ours, signs the published model knows | 84% | 95% | 3,411 |
| Published model (asl-realtime), same clips | 59% | 77% | 3,411 |
| Ours, new signs (WANT, YOU, NAME, HELP, ...) | 80% | 94% | 2,058 |

Ours chooses among 366 signs and the published model among 250. Both were tested on the same videos and on the
same landmarks from the app's own MediaPipe path. The model is a 9.3 MB ONNX file.

Caveat: ASL Citizen's training and test videos were recorded in the same way (home webcams, one sign per clip,
signer facing the camera), so live signing in a conversation, where the app has to find each sign's start and end,
will score lower. The next check is live use.

## The same model through the app's live path (WLASL)

`evaluation/wlasl_eval.py` on the 124 WLASL clips (different signers and cameras, never trained on) whose videos
still download, streamed through the app's live segmenter at 15 frames per second:

| | Published model | Ours |
|---|---|---|
| Whole clip, top-1 / top-5 | 46% / 69% | 71% / 88% |
| Whole clip without lip points, top-1 | 26% | 68% |
| Live (segmenter finds the sign), top-1 / top-5 | 47% / 61% | 67% / 83% |

Live numbers use hand detection at 0.35 confidence (0.5 gave 66% / 80% with our model) and the hand-entry trigger
(a sign opens as soon as a hand comes into view; without it, 64% / 79%). Longer or shorter pre-roll and pauses
(400 to 900 ms, 250 to 500 ms) changed live top-1 by at most one clip, so the segmenter settings were kept.

Two later changes to how a live sign is scored, same clips:

| Live, our model | Top-1 | Top-5 |
|---|---|---|
| As above | 67% | 83% |
| + average over trims of the sign's start and end (`ASL_SIGN_CROPS`) | 70% | 84% |
| + lighter prior on uncommon signs for a trained model (0.3 instead of 0.1) | 74% | 86% |

With the lighter prior, everyday signs stay at 76% top-1 and the rest rise from 61% to 72%.

### Back-to-back signs

In conversation the hands often go straight from one sign to the next. `evaluation/wlasl_pairs.py` joins 150 pairs
of these WLASL clips with no pause (frames without hands at the join are cut) and streams them through the live
path. A long segment is now tried as two signs and split when both halves read as different signs with at least
1.3 times the whole's confidence (and 0.3 each):

| Live, our model | Both signs, in order, top-1 | Both, top-3 | Each sign, top-1 | Single clips: top-1 / kept as one sign |
|---|---|---|---|---|
| No splitting | 23% | 36% | 45% | 74% / 97% |
| Split when the halves read better (as shipped) | 36% | 50% | 56% | 75% / 90% |
| Split whenever the halves read better (gain 1.0) | 38% | 56% | 61% | 75% / 80% |

The looser setting reads more pairs but splits one single sign in five, which adds a wrong word; the shipped setting
splits one in ten.
