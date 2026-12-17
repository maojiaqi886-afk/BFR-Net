# Attribution and source provenance

This repository contains modified Ultralytics source, distributed with its original
AGPL-3.0 license and source headers. See LICENSE. Do not replace the license with MIT.

The supplied server files were used for BFSA, DetectFR, feature reconstruction loss,
model parsing, configuration and the training loop. Supporting framework source was
copied from the available local Ultralytics tree, which identifies itself as 8.3.218.
The complete server framework revision has not yet been provided. Thus the source
tree is a release candidate, not an assertion that the historical server environment
has been recovered. See docs/RELEASE_CHECKLIST.md.

Paper-aligned changes include a working epoch callback, the published FAR schedule,
an inference bypass for FAR, stable checkpoint class imports, and adding the scalar
FAR objective once after summing the detection loss components. The supplied training
script instead added FAR to a vector of detection loss components and caught FAR
exceptions by dropping the auxiliary objective. The revised implementation fails
explicitly on a missing/broken auxiliary training path.

Six imports/registrations for absent experimental MultiScaleADown V3-V8 modules were
removed; none is used by the BFR-Net architecture. Additional framework modules are
retained for dependency compatibility, not claimed as new contributions or evaluated
components of BFR-Net.
