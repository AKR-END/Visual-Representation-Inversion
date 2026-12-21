# Visual Representation Inversion with Direct Ascent Synthesis

What can an image encoder recover about shape, texture and motion? These experiments optimize pixels against visual or text features and explore ways to carry that optimization across frames.

## Explore the experiments

| Starting point | What to inspect |
| --- | --- |
| [Original notebook](notebooks/original.ipynb) | Feature objectives and optimization at multiple resolutions |
| [Patch notebook](notebooks/patch.ipynb) | Local transformations, optical flow and image fusion |
| [DINO experiment](scripts/dino.py) | Alternative visual features |
| [Flow experiments](scripts/of.py) | Correspondence between consecutive frames |

## Prepare a short sequence

Use OpenCV for frame extraction. Put input clips in a local `clips/` directory. A frame rate of 10 here selects every tenth frame.

```bash
python -m pip install opencv-python
python extract_frames.py --input_dir clips --output_dir frames --frame_rate 10
```

For synthesis, review the [model loader](modules/main.py) and [augmentation code](modules/augmentations.py). The notebooks use PyTorch, torchvision, CLIP, OpenCLIP, SciPy, Pillow, NumPy and Matplotlib. Replace lab paths and choose available checkpoints before running. Some scripts also use experiment tracking.

Compare methods with the same reference, initial noise and optimization budget. Inspect individual frames and the full sequence to distinguish visual similarity from temporal stability.
