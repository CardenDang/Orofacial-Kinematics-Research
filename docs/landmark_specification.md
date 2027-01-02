# Speech-Specific Facial Landmark Specification

Audiovisual speech data processing and orofacial kinematic analysis

Specification draft 0.1 \| Current extraction pipeline: proposed label
v0.2 \| Supervisor: Dr. Li

# 1. Scope and status

Use a pretrained MediaPipe Face Landmarker to estimate external lip and
chin-surface motion during speech. Head reference points support
subsequent motion correction; they are not speech outcome measures. This
is an exploratory video-based method, not a direct mandibular
measurement or diagnostic tool.

The current baseline comprises 12 selected points from the 478-point
output. Five pilot speakers have undergone sampled-frame extraction;
single-frame count consistency was reported. Multi-frame anatomical
review is not yet confirmed. The configuration below records implemented
indices, not independently established anatomical accuracy.

# 2. Speech landmark definitions

| Index / name            | Anatomical target and purpose                              | Limitations / review criterion                         |
|-------------------------|------------------------------------------------------------|--------------------------------------------------------|
| 0 · upper_lip           | External upper lip midpoint; upper lip displacement.       | Verify vermilion boundary; sensitive to lip roll.      |
| 17 · lower_lip          | External lower lip midpoint; lower lip displacement.       | Check during teeth contact and lip eversion.           |
| 61 · right_mouth_corner | Subject-right external commissure; lip width.              | Check rounding, stretching and occlusion.              |
| 291 · left_mouth_corner | Subject-left external commissure; lip width.               | Same checks; verify side if video mirrored.            |
| 13 · inner_upper_lip    | Central inner upper lip boundary; aperture.                | May overlap lower point near closure.                  |
| 14 · inner_lower_lip    | Central inner lower lip boundary; aperture.                | Check teeth interference and closure.                  |
| 152 · central_chin      | Inferior midline chin contour; surface displacement proxy. | Not necessarily anterior chin marker; not bone motion. |

# 3. Head-motion reference landmarks

| Index / name          | Anatomical target and purpose                        | Limitations / review criterion             |
|-----------------------|------------------------------------------------------|--------------------------------------------|
| 10 · forehead         | Upper midline forehead; candidate pose reference.    | Near hairline; hair can obscure placement. |
| 168 · nasal_bridge    | Nasal root between eyes; candidate alignment anchor. | Check pose and bridge placement.           |
| 1 · nose_tip          | Nose tip; supplementary pose reference.              | Soft tissue can move; depth is estimated.  |
| 33 · right_eye_corner | Subject-right outer canthus; alignment and scale.    | Expression, squinting and occlusion.       |
| 263 · left_eye_corner | Subject-left outer canthus; alignment and scale.     | Same limitations; verify mirrored inputs.  |

# 4. Annotated coordinate example

![Annotated coordinate plot of speech and reference landmarks](landmark_coordinate_example.png)

Figure 1. Actual reported coordinates from the second of four console
runs supplied for the pilot. Green: speech points; blue: reference
points. Axes are normalized image coordinates; plot aspect is not
anatomical scale. Recording ID and frame index were not supplied with
this log. This is a coordinate illustration, not an annotated video
frame.

Required evidence before sign-off: insert an original and
selected-landmark frame from
outputs/annotated_frames/\<recording_id\>/frame\_####\_selected_landmarks.jpg,
with recording ID, frame index, actual timestamp and processing version.
Review all selected indices on the image.

# 5. Proposed additions and feature definitions

Lateral chin points: select subject-left and subject-right anterior
chin-surface candidates by inspecting the indexed mesh against the
Grigos Lab reference. Exact indices or interpolation rules remain
pending confirmation. Do not label these as direct jaw markers.

Inner lip contour candidate (ordered closed polygon): 78, 191, 80, 81,
82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88,
95. Verify ordering and boundary placement before adoption. This adds 18
unique points beyond 13 and 14; with two lateral chin points the
proposed total is 32, assuming distinct indices.

Use pixel coordinates (x × image width, y × image height) before
geometric calculations. Estimate a 2D similarity alignment from
validated stable reference points to a recording-specific reference
frame; assess residuals and exclude unreliable anchors. Let S be a
stable reference distance, e.g., baseline outer-eye-corner distance. Do
not assume this corrects out-of-plane rotation.

| Feature                            | Proposed operational definition                                                                              |
|------------------------------------|--------------------------------------------------------------------------------------------------------------|
| Lip aperture                       | Distance between 13 and 14 after alignment, divided by S; flag overlap/closure uncertainty.                  |
| Lip width                          | Distance between 61 and 291 divided by S.                                                                    |
| Lip opening area                   | Shoelace polygon area of verified inner contour divided by S²; flag self-intersections.                      |
| Upper / lower lip displacement     | Aligned position of 0 / 17 minus baseline position, divided by S; retain horizontal and vertical components. |
| Chin-surface displacement          | Same displacement definition for 152 and approved lateral points; no direct mandibular inference.            |
| Velocity / acceleration (optional) | Time derivatives of cleaned trajectories using actual timestamps; document smoothing and units.              |

# 6. Coordinate and storage conventions

Preserve normalized x, y and model-relative z as raw outputs; z is not
calibrated depth. Store one row per decoded frame with recording ID,
frame index, actual presentation timestamp, coordinates,
detection/quality flags and processing version. Retain missing rows with
blank coordinates. Do not interpret unpopulated per-point visibility as
measured confidence.

Keep raw and cleaned trajectories separate. Record interpolation rules,
gap limits, jump criteria, smoothing settings, model asset hash,
MediaPipe version, script commit and configuration version. Link to Task
1 metadata using unchanged recording IDs.

# 7. Relationship to NYU Grigos Lab

The supplied Grigos Lab description uses small reflective markers and
high-speed optical tracking to measure three-dimensional lip and
jaw-region movements during speech and other facial movements. The
reference photograph identifies markers on the lips, jaw region, nose
and forehead. It motivates anatomical targets but does not establish
exact MediaPipe index correspondence.

| Grigos Lab approach                                   | Current video-based adaptation                                                                       |
|-------------------------------------------------------|------------------------------------------------------------------------------------------------------|
| Physical reflective markers on selected surface sites | Pretrained model estimates facial mesh points from image appearance.                                 |
| High-speed optical 3D motion tracking                 | Existing audiovisual recordings; sampling limited by source frame rate.                              |
| Physical marker trajectories in 3D                    | Normalized image coordinates and uncalibrated model-relative depth; primary proposed analysis is 2D. |
| Lip and jaw-region marker movement                    | External lip and chin-surface proxies; inferior chin point may differ from anterior marker location. |
| Forehead / nose reference sites                       | Candidate upper-face and nose mesh points; not equivalent to a rigid marker assembly.                |

The adaptation cannot establish equivalence to optical motion capture,
physical millimetre measurements, or clinical validity without
independent calibration and validation. Discuss anatomical mismatches
with the research team before freezing the specification.

# 8. Validation and acceptance

Review representative closed, partially open, widely open, rounded and
stretched mouth configurations for each of the five pilot speakers; add
lip-to-teeth contact where available. Proposed initial scope: 25–30
frames, not a mandated sample size. Grade lip, chin and reference
placement as pass, fail or uncertain; document individual problematic
indices and missing configurations.

Save assessments to data/metadata/landmark_validation.csv. A 478-point
detection is a structural check only. Review continuous trajectories,
missed detections, abrupt jumps and reference stability; generate 3–5
annotated videos and trajectory plots. Keep TCD-TIMIT and GRID
provenance separate; pilot results do not establish population norms.

# 9. References and outstanding review

NYU Grigos Lab, research methods reference:
https://wp.nyu.edu/grigoslab/?page_id=154 (description and photograph
previously supplied by researcher).

MediaPipe Face Landmarker documentation:
https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python
(reference for implementation; topology candidates require local
verification).

Before approval: confirm lateral chin indices, verify inner contour,
insert real annotated frame, complete validation CSV, and obtain
research-team review. Record approval date and revised specification
version.
