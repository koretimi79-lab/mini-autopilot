# Mini Autopilot

A small self-driving system, built from scratch: a 3D driving simulator, a neural network that sees the road through a camera, and a controller that steers, follows traffic and brakes in emergencies.

The network gets one 160 × 80 camera picture at a time. It never sees the map or the car's position.

![The car brakes for a stopped car, waits, and drives on](docs/demo.gif)

The blue ribbon is where the network thinks the lane goes. The corner marks are where it thinks the car ahead is. [Watch the full minute](docs/demo.mp4).

> A student project in a simulator. Not affiliated with Tesla, and not for use in a real vehicle.

## Results

120 drives (42 km) on 20 roads that were not used for training or tuning, in day, overcast and dusk light. **No crashes, and it never left the road.**

| Test (20 drives each) | Crashes | Average distance from lane center | Closest gap |
|---|---|---|---|
| One lap of an open road | 0 | 7.7 cm | – |
| Follow a car that keeps changing speed | 0 | 5.9 cm | 9.5 m |
| The car ahead brakes hard to a stop | 0 | 5.9 cm | 3.7 m |
| A car is parked in the lane | 0 | 5.9 cm | 3.6 m |
| A stopped car appears 20 m ahead | 0 | 6.4 cm | 1.4 m |
| Start 1 m off center, on the line | 0 | 8.9 cm | – |

On the open road, the farthest it got from the lane center was 32 cm. A tire touches the line at 85 cm. Given the simulator's exact answers instead of the network, the same controller averages 6.9 cm, so the network costs less than a centimeter.

### Weather it was never trained on

| Per picture (1,200 each) | Path error at 12 m | Gap error | Cars seen that weren't there |
|---|---|---|---|
| Day | 12 cm | 5% | 1.3% |
| Overcast | 12 cm | 5% | 1.5% |
| Dusk | 12 cm | 5% | 0.7% |
| **Fog (never trained on)** | 27 cm | 12% | 6.6% |
| **Night (never trained on)** | 36 cm | 27% | **94.5%** |

It also finished 40 fog drives and 40 night drives without a crash, but **it does not really work at night**. It sees cars that aren't there on almost every empty road, and that makes it drive cautiously. Counting crashes alone would have hidden this.

## How it works

```mermaid
flowchart LR
    Sim[Simulator] -->|camera picture| Net[Vision network<br/>711k parameters]
    Net -->|8 points along the lane| Steer[Steering<br/>pure pursuit]
    Net -->|8 points along the lane| Speed[Speed control]
    Net -->|car ahead? how far?| Track[Tracker<br/>smooths the gap]
    Track --> Speed
    Steer --> Car[Car physics]
    Speed --> Car
    Car --> Sim
```

| Path | What it does |
|---|---|
| `autopilot/road.py` | Makes random roads |
| `autopilot/world.py` | Moves our car and the traffic |
| `autopilot/camera.py` | Draws what the camera sees |
| `autopilot/perception.py` | The neural network |
| `autopilot/control.py` | Steering, speed and emergency braking |
| `autopilot/scenarios.py` | The driving tests |
| `drive.py` | The live demo |
| `make_data.py`, `train.py` | Make the pictures and train the network |
| `evaluate.py`, `evaluate_vision.py` | Produce the results above |

The simulator, network and controller are all in this repo. NumPy does the math, Pillow fills in shapes, PyTorch trains the network and pygame opens the window.

[docs/WALKTHROUGH.md](docs/WALKTHROUGH.md) explains each design decision.

## Run it

You need Python 3.11 or newer. The trained network is included.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python drive.py
```

| Key | What it does |
|---|---|
| Space | Turn the autopilot on or off |
| Arrows | Drive it yourself, with the autopilot off |
| L | Add or remove a car ahead |
| B | Make that car stop, or go again |
| P | Block the road 20 m ahead |
| W | Change the weather |
| N | New road |

### Train it yourself

```bash
python make_data.py        # 63,000 pictures, 2.4 GB in data/
python train.py            # uses the GPU on a Mac or an NVIDIA card if there is one
python evaluate.py         # drives every test
python evaluate_vision.py
```

On a 4-core machine with no GPU, these took about 8, 13, 20 and 1 minutes. To also train the comparison network from the walkthrough, run `python train.py --data centered` before evaluating.

### Test it

```bash
pip install -r requirements-dev.txt
pytest
ruff check .
```

## Limits

- The world is simple: flat roads, clear lane lines, and one lane each way. There are no junctions, traffic lights or pedestrians.
- Real camera pictures look nothing like these, so the network would not work on a real road.
- Other cars follow their lanes perfectly and never swerve.
- It looks at one picture at a time, so it can only work out speeds by comparing gaps over time.
