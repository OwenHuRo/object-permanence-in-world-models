# Object Permanence in World Models

## Final report

[Report PDF](vjepa_permanence/report/report.pdf) · [LaTeX source](vjepa_permanence/report/report.tex)

Where the code for each part of the report lives:

| Report | Folder |
|---|---|
| §3, §4.1–4.3, Tables 1–4: probes, Wan knows vs. shows, V-JEPA 2 fine-tuning, real-video (Rubric) evaluation | [vjepa_permanence/code](vjepa_permanence/code/README.md) |
| §4.3, Fig. 2: V-JEPA 1 and DINO-Foresight | [cross_model_generality](cross_model_generality/README.md) |
| §4.4, Table 5: moving targets, occlusion age, zero visibility, constant-velocity baseline | [occlusion_motion_analysis](occlusion_motion_analysis/README.md) |
| §4.4: image displacement | [image_displacement](image_displacement/README.md) |
| §4.5, Appendix C: λ sweep | [vjepa_permanence/code](vjepa_permanence/code/README.md) (`sweep_lambda.py`), results in `results/perm_lambda_sweep/` |
| Appendix A: Wan reappearance example | [reappearance_experiment](reappearance_experiment/README.md) |
| Appendix D: mass loss and appearance memory | [target_probability_mass_loss](target_probability_mass_loss/README.md), [fixed_appearance](fixed_appearance/README.md) |
| Appendix E: velocity probe | [velocity_probe](velocity_probe/README.md) |
| §5: augmented teacher (in progress) | [vjepa_permanence/code](vjepa_permanence/code/README.md) (`train_teacher.py`, `aug_aws.sh`) |

## Cross-model generality on Kubric

We tested whether the permanence supervision used with V-JEPA 2 also improves hidden-object localization with V-JEPA 1 and DINO-Foresight. [Results (report Fig. 2) and protocols](cross_model_generality/README.md)

## Reappearance after occlusion

This experiment follows the Brisk iced tea carton (object 19) in Kubric validation scene 03670. The target is fully hidden in frames 10–17 and first reappears in frame 18. We compare Wan2.1-VACE-1.3B continuations from frames 9 and 17 with one-step forecasts that receive each new observation.

[Experiment setup and figure key](reappearance_experiment/README.md) · [Target crop comparison](outputs/scn03670_obj19_wan_vace/reappearance_controls.png) · [Synchronized video](outputs/scn03670_obj19_wan_vace/synchronized.mp4)

## Occlusion event table

The [event table](occlusion_analysis/occlusion_events.csv) lists 264 occlusion events from the TCOW Kubric Random validation split. Each row follows one target that was visible immediately before becoming fully occluded for at least eight consecutive frames.

Use `scene`, `object_index`, and `start_frame` together to identify an event. Object indices and frame numbers start at zero. Both `start_frame` and `end_frame` are inclusive. The `motion_class` labels are exploratory classifications based on the target's 3D trajectory.

## Download the videos and annotations

[Download the Kubric Random validation split (ZIP)](https://tri-ml-public.s3.amazonaws.com/datasets/tcow/val_3600_3799.zip) from the [official TCOW project](https://tcow.cs.columbia.edu/).

Extract the archive outside this repository. To open an event's video, find the directory containing the `kubcon_v10_scn*` scene folders and append the row's `rgb_video` path. For example, if that directory is `~/datasets/tcow/kubric_random/val/`, the video for scene 03601 is `~/datasets/tcow/kubric_random/val/kubcon_v10_scn03601/kubcon_v10_scn03601_p0_v0_rgb.mp4`.
