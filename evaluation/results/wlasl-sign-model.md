# Pretrained sign model on WLASL clips

Real ASL videos the model was never trained on: 124 WLASL clips of 114 of its 250 signs
(the clips whose direct download links still work; YouTube links skipped). Each clip went through the app's live
code path at 15 frames per second. Accuracy counts every clip, so a clip with no hands found counts as a miss.

| Path | Top-1 | Top-5 |
|---|---|---|
| Whole clip (hands, arms, lips) | 46% | 69% |
| Whole clip, no lip points | 26% | 50% |
| Live: online segmenter, best segment (top-3 shown in captions) | 43% | 58% |

The live segmenter cut 94% of the clips into exactly one sign.
Median time per frame for MediaPipe (hands, pose, face): 44 ms; per sign for the model:
2.0 ms (5.19 MB model file, CPU).

For reference, the model's authors report 55% top-1 on 831 WLASL clips through MediaPipe Holistic; this app runs the
separate hand, pose and face landmarkers instead (they stream faster and the face model only runs while hands are up).
Lip points matter: without them top-1 drops by about 20 points, so keep the face in the picture.

WLASL clips are short, well lit and centred, so this is a check that the model and the app's preprocessing work
together on real signing, not a measure of accuracy on a live webcam.
