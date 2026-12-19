# MyoHand demo

MyoSuite's MyoHand (right forearm and hand: 23 joints, 39 muscles) driven by this repo's controllers, with the index
fingertip as the task. Drag the red sphere and the fingertip follows it.

## Run

Python 3.10+ with mujoco 4.1.0, numpy, scipy and daqp. From the folder that contains `robot.py`:

```bash
pip install "mujoco==4.1.0" numpy scipy daqp     # or: uv run --no-project --with "mujoco==4.1.0" --with numpy --with scipy --with daqp python myohand/demo.py
python myohand/demo.py                           # ID-CLF-QP (default)
python myohand/demo.py --controller icqp         # or ic | uic | icqp | clfqp | id-clf-qp | id-clf-qp+slack
python myohand/demo.py --headless 6              # no window: every controller on a scripted target
python myohand/demo.py --log                     # record every tick to myohand/logs/*.npz
```

On macOS the viewer needs `mjpython myohand/demo.py`.

## Controls

- Double-click the red sphere to select it, then hold **Ctrl and drag with the right mouse button**.
- Keypad **1–6** switch controller live (1 ic, 2 uic, 3 icqp, 4 clfqp, 5 id-clf-qp, 6 id-clf-qp+slack); keypad **0**
  resets the hand to its settled start. Space pauses.
- The terminal prints the fingertip error, the mean muscle activation and the real-time factor.

## Status

ID-CLF-QP's settings in robot.py (`myohand`: Kp 100, reg_qdd 0.05, e 0.2) were tuned on 8 of 24 reach cases (12
targets 6-20 cm away, step and ramp, 5 s hold). With them it ends within 5 mm on 13 of 24 cases (median final error
1.1 mm), and on 9 of the 16 cases not used for tuning. Up to about 14 cm it nearly always reaches the target; on moves of
15 cm or more it stalls about 29 mm off (median), as IC-QP does. The baselines use settings copied from the MyoSuite
finger, untuned for the hand. CLF-QP fails: its QP is infeasible at almost every step and it applies zero input.

`Robot('myohand5')` tracks all five fingertips (a 15-D task, model `myohand5_control.xml` with one target per tip). It
shares `myohand`'s settings. This demo drives the index fingertip only.

## Model

`mujoco_models/myohand/`: vendored from MyoHub/myo_sim at commit 33f3ded (Apache-2.0, see LICENSE there), with the
integrator changed to implicitfast and a mocap target added (details in `myohand_control.xml`).
