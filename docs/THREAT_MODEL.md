# Threat model
| Attack | Coverage |
|---|---|
| Printed photo, flat phone photo | PAD planarity and challenge-response, experimental |
| Replayed video of a real face | Weak. Challenge-response with random prompts helps; SceneLock helps only if the screen light echo is measurable. Not validated |
| Deepfake / face swap on the camera feed | Heuristic only. No trained model. Not validated |
| Virtual camera / injection | Camera label heuristic, trivially bypassed |
| Compromised browser or OS | Out of scope. Client-side code can be modified by the user |
| 3D mask | Not addressed |
Client-side only: a real deployment needs server-side verification, attestation and a calibrated recognition model.
