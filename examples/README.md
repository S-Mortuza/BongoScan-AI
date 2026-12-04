# Example files

`inputs/` contains original public sample images from the supplied demo pack.
Their matching annotated outputs are in `../assets/predictions/`.

`crops/` contains three original downloadable crop ZIPs. Each ZIP includes
`detections.json` and a `crops/` directory. Metadata preserves the original run's
absolute crop paths; after extraction, use the corresponding relative file
under `crops/<class>/` on your machine.

The Langal, Sangbad Prabhakar, and PID webpage examples are paired with their
supplied outputs. The periodic table is an out-of-domain stress example and
shows incomplete detection. There is no hand-labeled ground truth or accuracy
score for these images in this package.

See [attribution](../docs/ATTRIBUTION.md) for each image's source and terms.
