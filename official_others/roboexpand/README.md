<h1 align="center">RoboExpand</h1>
<p align="center"><strong>A Real2Sim2Real Data Engine with Agentic Reconstruction and Multi-View Video Generation</strong></p>
<p align="center">
  <a href="https://arxiv.org/abs/2611.36418"><img alt="Read the paper on arXiv" src="https://img.shields.io/badge/arXiv-2611.36418-B31B1B"></a>
  <a href="https://roboexpand.github.io/"><img alt="Visit the project page" src="https://img.shields.io/badge/Project-Website-37668A"></a>
  <a href="#watch-the-four-tasks"><img alt="Watch the task demos" src="https://img.shields.io/badge/Videos-Task_Demos-16786F"></a>
  <a href="https://huggingface.co/papers/2611.36418"><img alt="Read the paper on Hugging Face" src="https://img.shields.io/badge/Hugging_Face-Paper-EFC34F"></a>
</p>

One demonstration shows a robot picking up a lemon and placing it in a tray. How do you train for a lemon that starts farther away, or a scene lit in red? **RoboExpand** starts with one recorded demonstration. It reconstructs the interaction in simulation, plans reaches for new object positions, and generates synchronized video for the head and wrist cameras. Every generated episode retains the robot actions and states associated with the motion.

![One real demonstration is reconstructed in simulation, expanded to new object layouts, and rendered from multiple cameras.](https://roboexpand.github.io/assets/figures/teaser.webp)

## Watch the four tasks

Play each demo below to follow the task from the original recording through simulation to the generated video.

<table>
  <tr>
    <td width="50%" valign="top">

https://github.com/user-attachments/assets/c048fd3d-35dd-4c69-8115-234a2e07a81d

<strong>Lemon placement</strong> · Astribot<br>Pick up the lemon and release it inside the tray.

</td>
    <td width="50%" valign="top">

https://github.com/user-attachments/assets/d55f84c7-82a6-4afd-9dbd-7be2a86ff5db

<strong>Cup handover</strong> · Astribot<br>Lift the cup off its stand and transfer it from the right gripper to the left.

</td>
  </tr>
  <tr>
    <td width="50%" valign="top">

https://github.com/user-attachments/assets/fcc3fd5d-5ead-4eb7-b4d3-18706c8132c0

<strong>Drawer loading</strong> · AgileX<br>Open the drawer with one arm, place a mangosteen inside with the other, then close it.

</td>
    <td width="50%" valign="top">

https://github.com/user-attachments/assets/a8eba157-eabe-4ef7-bdfb-d0cc47ae2263

<strong>Corn placement</strong> · Tienyi 2.0<br>Grasp the ear of corn and carry it to the basket.

</td>
  </tr>
</table>

## From a recording to a training episode

1. **Reconstruct the interaction.** The agent replays the recorded actions and compares contact and object motion against the real video. For the lemon, a revised thickness fit the wrist-camera images slightly better but made the fit worse in the head view. The agent kept the previous geometry. During replay, checking when contact actually ended also caught a lemon that slipped out before the gripper opened.
2. **Plan for a new layout.** Moving an object changes where the gripper needs to approach and close. The agent reuses motion segments that still fit and replans the affected segments. Across nine simulated tasks, it found plans for **720 of 768 sampled layouts (93.8%)** before execution checks.
3. **Generate synchronized views.** Simulated depth supplies the motion of each camera view. Reference images guide appearance, and the video model exchanges information across cameras. The resulting head, left-wrist, and right-wrist recordings can be paired with the simulator’s actions and states for policy training.

### Reconstructed simulation assets

The gallery includes rigid bowls and fruit, articulated objects such as the drawer, and deformable objects such as the garment and pillow. The reconstruction agent uses camera views to fit the shapes and replays the recorded actions to check how objects respond to contact.

<table>
<tr>
<td width="55%" valign="top">
<a href="https://roboexpand.github.io/assets/figures/reconstruction.webp"><img src="https://roboexpand.github.io/assets/figures/reconstruction.webp" alt="Reconstructed simulation objects, including a drawer, cup stand, bowls, fruit, garment, and pillow" width="100%"></a>
<br><strong>Reconstructed objects</strong> · Select the figure to enlarge it.
</td>
<td width="45%" valign="top">

<img src="assets/asset-scene.webp" alt="Automatically looping view of reconstructed simulation assets" width="100%">

<strong>Assets in simulation</strong>

</td>
</tr>
</table>

[Compare the real objects with their simulation renderings in Figure S1](https://arxiv.org/html/2611.36418v2#A1.F1)

### Inside a generated episode

Watch the lemon in the head view and the gripper in the wrist views. Each row opens a three-camera clip from the generated training data.

| Lighting | Head and wrist views |
| --- | --- |
| **Default lighting** | [![Generated head and wrist views in default lighting](https://roboexpand.github.io/assets/posters/dataset-lemon-default-generated_three_views.jpg)](https://roboexpand.github.io/assets/roboexpand-generated-datasets-cases/07_lemon_ep00/generated_three_views.mp4) |
| **Red lighting** | [![Generated head and wrist views in red lighting](https://roboexpand.github.io/assets/posters/dataset-lemon-red-generated_three_views.jpg)](https://roboexpand.github.io/assets/roboexpand-generated-datasets-cases/10_lemon_red_ep00/generated_three_views.mp4) |

## Real-robot results

We fine-tuned a π₀.₅ policy with **80 demonstrations per task** from each training source. In the default scene, each task and training source had 10 physical trials. The entries below count trials in which the robot completed the entire task.

| Task | Raw simulation | RoboExpand | Real demos |
| --- | ---: | ---: | ---: |
| Lemon placement | 6/10 | **9/10** | 10/10 |
| Cup handover | 2/10 | **6/10** | 5/10 |
| Drawer loading | 4/10 | **7/10** | 8/10 |
| Corn placement | 4/10 | **7/10** | 7/10 |
| **Average success** | **40.0%** | **72.5%** | **75.0%** |

### What happens when the scene changes?

We also tested the two Astribot tasks under red, green, and blue light, on a different tablecloth, and with distractor fruit or a different cup color. For each task, one policy trained on 80 real demonstrations from the default scene. The other trained on 80 synthetic episodes covering the default scene and all five variations. Across the ten task–condition pairs, the synthetic mix achieved **68%** mean success and default-scene real training achieved **39%**.

The largest difference appeared when other fruit surrounded the lemon. The real-data policy completed **0 of 10** placements in that condition, and the RoboExpand policy completed **7 of 10**. On cup handover, the gains came from changes in lighting. [Watch a physical rollout with fruit distractors](https://roboexpand.github.io/assets/web/rollout-lemon-clutter.mp4) · [See the full experimental breakdown](https://arxiv.org/html/2611.36418v2#S4.T5)

## License

The RoboExpand code is licensed under the [Apache License 2.0](LICENSE). Third-party components are subject to their respective licenses.

## Citation

If you use RoboExpand in your research, please cite:

```bibtex
@misc{luo2026roboexpandreal2sim2realdataengine,
  title         = {RoboExpand: A Real2Sim2Real Data Engine with Agentic Reconstruction and Multi-View Video Generation},
  author        = {Yifan Luo and Xin Wu and Xiancong Ren and Chenhui Deng and Huimin Ma and Jianxin Sun and Yifan Sun and Qinfan Zhang and Han Dong and Jin Xu and Zhiheng Liu and Chen Sun and Yong Dai and Bing Su and Xiaozhu Ju},
  year          = {2026},
  eprint        = {2611.36418},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2611.36418}
}
```
