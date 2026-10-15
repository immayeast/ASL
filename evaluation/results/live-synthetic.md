# Live translation: synthetic streams

**SYNTHETIC BENCHMARK.** Procedurally generated landmark streams from simplified, non-linguistic prototypes, streamed frame by frame through the live translator. These numbers test the streaming pipeline and are NOT evidence of real-world ASL recognition performance.

- Model: `synthetic-20261015170309` (trained on synthetic signers without transition movements)
- Streams: 36 (126 signs; 30/15/10 fps; 0.5-1 s pauses between signs)

| Metric | Value |
|---|---|
| segmented_correctly | 0.9444 |
| extra_segments_per_stream | 0.167 |
| utterance_end_correct | 0.8889 |
| caption_correct_and_accepted | 0.5794 |
| caption_wrong_but_accepted | 0.1429 |
| caption_uncertain | 0.1508 |
| caption_unrecognized_or_missed | 0.127 |
| caption_delay_after_sign_ms_p50 | 850.0 |
| compute_per_frame_ms_p95 | 2.71 |
| caption_correct_and_accepted at 30 fps | 0.619 |
| caption_correct_and_accepted at 15 fps | 0.5952 |
| caption_correct_and_accepted at 10 fps | 0.5238 |
