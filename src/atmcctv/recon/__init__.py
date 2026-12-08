"""Multi-view frontal face reconstruction (investigative visual aid, never used for matching).

Stages (see docs/face_reconstruction.md):
  1  keyframes.py   app env    angle-diverse keyframes, occlusion masks, raw identity centroids
  3  ext/geom.py    recon env  shared-identity FLAME fit, visibility-weighted UV fusion, frontal render
  4  ext/restore.py recon env  CodeFormer (forensic, high fidelity) / OSDFace (visual) restoration
  5  verify.py      app env    dual-backbone identity audit, labelled outputs, contact sheet
  pipeline.py orchestrates them for the `reconstruct` job.
"""
