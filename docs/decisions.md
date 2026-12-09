# Project decisions

Decisions and suggestions made by the project owner (Kikki) while building this app, grouped by topic. Dates are 2026.

## Direction and scope
- **Oct 15:** Build ASL Bridge from scratch as an agentic interpreter (not a chatbot or a plain classifier), for a university course. Repo: `immayeast/ASL`.
- **Oct 15:** Translate live, while the person signs, not only from uploaded clips.
- **Oct 15:** Idea for later: an educational mode that teaches signing interactively.
- **Oct 16:** Pivot to a conversation in ASL. The agent replies in ASL or in words.
- **Oct 16:** The conversation must be time-sensitive and light to run. The agent may infer meaning when a sign isn't clearly recognized.
- **Oct 24:** The conversation with the signer is the most important feature. Keep only the necessary features for now.
- **Oct 25:** Rename the app from "ASL Bridge" to "ASL Conversation Agent".

## Recognition model
- **Oct 15:** Train a real model, since the demo isn't accurate translation.
- **Oct 15:** Train locally on the Mac (not in a Kaggle notebook), keeping the private code off third-party services.
- **Oct 15:** Use Microsoft's ASL Citizen dataset first and Kaggle's ASL Signs later.
- **Oct 16:** Move from the demo to a real model. The open pretrained models were not good enough, so train our own.
- **Oct 16:** Don't be limited to existing models. Measure hands relative to the head and shoulders, and use facial expression.
- **Oct 16:** Suggested lowering resolution or colouring fingers for speed. Not adopted, because both would hurt tracking.
- **Oct 16:** Detect hands better, catch the start of a sign, and read signs in relation to the head.
- **Oct 17:** Use the Kaggle ASL Signs data and the 1st-place write-up to improve accuracy and speed.
- **Oct 17:** Break hands down further and compare with the eyes, ears, nose, eyebrows and mouth to keep readings consistent.
- **Oct 22:** Use more of MediaPipe's output (for example hand depth) for more precise recognition.
- **Oct 24:** Recognition must be faster and read both hands at once.
- **Oct 25:** Make recognition faster with a layered system: an early-guess layer on the same PR, plus a stop detector. Lowering the hands sends the sentence, with no special gesture needed.
- **Oct 25:** Grid the signer's face features and use relative distances to verify uncertain words. Tested: no real gain, since the model already sees face-relative positions.
- **Oct 26:** Keep training longer than one 7-hour run by continuing from the best checkpoint.

## Fingerspelling
- **Oct 17:** Add an alphabet section for spelling names and correcting words the agent misread.
- **Oct 26:** Train the fingerspelling reader overnight on the Kaggle fingerspelling data.
- **Oct 27:** Show the signed reply for the whole message, fingerspelling words that have no sign. This lifted the cap of about 10 signs.
- **Oct 27:** Repeated letters (the K in "kikki") must be picked up. A small slide or bounce now reads as a double letter.
- **Oct 27:** Next: a practice mode for spelling chosen words, plus an overnight fine-tune on the owner's own hand.

## Camera framing
- **Oct 27:** Locate the signer's face and hands rather than using the whole frame.
- **Oct 27:** The model matters more than the look, so changing what the webcam sends is fine.
- **Oct 27:** Make the frame follow the signer smoothly instead of staying fixed on screen.
- **Oct 27:** Whole frame read spelling slightly better, so it is the default again. The follow-box stays available as `?frame=follow`.

## Agent behaviour and memory
- **Oct 16:** Don't keep asking questions. Give options to choose from, and learn from the picks while inferring.
- **Oct 16:** The agent must actually converse and say things, not only interpret.
- **Oct 17:** No repeated confirmations. Offer interpretations and choices drawn from the conversation.
- **Oct 17:** Use facial grammar: raised eyebrows mark a yes/no question, lowered eyebrows a wh-question.
- **Oct 24:** The agent should see the signs and open the conversation itself.
- **Oct 24:** Remember previous topics so the conversation builds up.
- **Oct 25:** Don't cling to old topics. Follow the signer's lead the way a person would.
- **Oct 27:** Only recall memory from earlier calls when asked. Never assume a name that hasn't been spelled in this call.

## Signed replies
- **Oct 16:** The agent replies in ASL (signed back) or in words.
- **Oct 27:** Sign the whole reply, not only part of it (see Fingerspelling).

## UI
- **Oct 15:** Live view like a FaceTime call: full-screen camera, with each translated word floating over the video.
- **Oct 16:** Keep a contemporary, minimal video-call interface that allows real-time conversation.
- **Oct 24:** Make Talk the whole app and hide the other pages.
- **Oct 25:** Make it Deaf-friendly: text and signed replies take the most space, and speech is secondary.
- **Oct 25:** Make the info corners less prominent, and keep everything they show truthful.

## LLM choice
- **Oct 15:** Use OpenRouter for LLM access, alongside Anthropic.
- **Oct 15:** Use GPT-6 Luna as the model.
- **Oct 22:** Add direct OpenAI support, and warn visibly when the agent falls back to rule-based replies.
- **Oct 24:** Connect the NYU workshop gateway, built and tested on the Mac through Remote Control.
- **Oct 24:** Switch the agent's model to Claude Haiku 5.5 on the workshop page for faster replies.
