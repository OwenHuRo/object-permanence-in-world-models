# Object Permanence in World Models

## Cross-model generality on Kubric

We tested whether the permanence supervision used with V-JEPA 2 also improves hidden-object localization with V-JEPA 1 and DINO-Foresight. [Table 4 results and protocols](cross_model_generality/README.md)

## Reappearance after occlusion

This experiment follows the Brisk iced tea carton (object 19) in Kubric validation scene 03670. The target is fully hidden in frames 10–17 and first reappears in frame 18. We compare Wan2.1-VACE-1.3B continuations from frames 9 and 17 with one-step forecasts that receive each new observation.

[Experiment setup and figure key](reappearance_experiment/README.md) · [Target crop comparison](outputs/scn03670_obj19_wan_vace/reappearance_controls.png) · [Synchronized video](outputs/scn03670_obj19_wan_vace/synchronized.mp4)

## Occlusion event table

The [event table](occlusion_analysis/occlusion_events.csv) lists 264 occlusion events from the TCOW Kubric Random validation split. Each row follows one target that was visible immediately before becoming fully occluded for at least eight consecutive frames.

Use `scene`, `object_index`, and `start_frame` together to identify an event. Object indices and frame numbers start at zero. Both `start_frame` and `end_frame` are inclusive. The `motion_class` labels are exploratory classifications based on the target's 3D trajectory.

## Download the videos and annotations

[Download the Kubric Random validation split (ZIP)](https://tri-ml-public.s3.amazonaws.com/datasets/tcow/val_3600_3799.zip) from the [official TCOW project](https://tcow.cs.columbia.edu/).

Extract the archive outside this repository. To open an event's video, find the directory containing the `kubcon_v10_scn*` scene folders and append the row's `rgb_video` path. For example, if that directory is `~/datasets/tcow/kubric_random/val/`, the video for scene 03601 is `~/datasets/tcow/kubric_random/val/kubcon_v10_scn03601/kubcon_v10_scn03601_p0_v0_rgb.mp4`.
