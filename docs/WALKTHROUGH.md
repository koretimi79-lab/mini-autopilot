# Walkthrough

Read this next to the code. Each section covers one decision, why it was made, and where it lives.

## The loop

Twenty times a second:

1. The simulator draws what the camera sees (`camera.py`).
2. The network turns that picture into a path and a car-ahead reading (`perception.py`).
3. The controller turns those into steering and braking (`control.py`).
4. The car moves (`world.py`).

The network never gets the car's position, the map or the other cars. The picture is all it has. The controller also knows the car's own speed, as a real car would.

## 1. Drawing the road (`camera.py`)

The camera works backwards from each pixel. A pixel looks along a ray, and below the horizon that ray hits the ground somewhere. With the camera 1.4 m up and focal length `f` in pixels, a pixel `r` rows below the horizon sees the ground `f × 1.4 / r` meters ahead.

Next, that spot needs a color. `RoadMap` stores how far each half-meter cell of ground is from the road's center line. Blending between cells gives a smooth distance, so a line painted "3.6 m from the center" has a clean edge even though the map is coarse.

## 2. Predicting a path instead of a steering angle (`perception.py`)

The simplest design goes straight from picture to steering angle. This one predicts eight points on the lane center, 4 to 35 m ahead, and lets ordinary code steer along them.

- **You can see what it is thinking.** The blue ribbon in the demo is the network's output. When it goes wrong, you can tell whether the seeing or the driving failed.
- **One prediction does two jobs.** The same path sets the steering and warns of bends early enough to slow down.
- **Steering can change without retraining.** The network knows nothing about the car's wheelbase or speed.

The network has one shared encoder and two outputs ("heads"): the path, and the car ahead. Both need to understand the road, so they share that work.

The gap is predicted as a logarithm. Being 1 m wrong matters at 5 m and barely matters at 40 m, and a log makes the network care about the percentage error.

## 3. Practicing mistakes (`make_data.py`)

If the training pictures only show perfect driving, the network never learns what to do after a small mistake. The car drifts a little, sees a view it has never seen, predicts badly, and drifts more. This is called **covariate shift**.

So most training pictures are taken from the wrong place: up to 1.5 m off center and turned up to 12°. The label is still the correct path.

To check that this matters, a second network (`vision_centered`) was trained on 30,000 pictures taken only from the center of the lane:

- **On pictures taken off center**, its path was wrong by 102 cm at 12 m ahead. The main network was wrong by 14 cm.
- **Driving**, it left the road in 1 of 10 laps on the validation roads, and in 1 of the 20 test drives that start 1 m off center. The main network never did.
- **When nothing goes wrong, it holds the center slightly better** (4.1 cm average error against 7.7 cm), because all of its training went into that one view.

So the gain is recovery, not everyday accuracy, and with a good controller the failures are rare.

Training roads, validation roads and test roads use different random seeds, so no road appears in two sets.

## 4. Steering (`control.py`, `steer_along`)

This is **pure pursuit**. Pick a point on the path, farther away at higher speed, and find the circle that starts along the car's heading and passes through that point. The steering angle for that circle is `atan(2 × wheelbase × y / distance²)`, where `y` is how far left the point is.

Picking a near point makes the car twitchy. Picking a far one makes it cut corners.

## 5. Speed (`control.py`)

**Bends:** going round a bend pushes you sideways by `speed² × curvature`. Limiting that to 2.5 m/s² gives a top speed for each part of the path. The car also checks that it can brake to that speed in time.

**Traffic:** the **Intelligent Driver Model** is one formula that speeds up on an empty road and eases off as the gap shrinks towards the one it wants. That gap grows with speed and with how fast it is closing.

**Emergencies:** stopping from a closing speed `v` within distance `d` takes `v² / 2d` of braking. If that is more than comfortable braking (4 m/s²), the car brakes as hard as it can.

## 6. Smoothing the gap (`control.py`, `LeadTracker`)

One picture gives a noisy gap and says nothing about speed. An **alpha-beta filter**, a simple relative of the Kalman filter, handles both. It predicts the next gap, compares that with the new reading, and corrects the gap and the speed by part of the difference.

A car has to be seen three frames in a row before it counts, so a single false sighting cannot slam on the brakes. The cost is about a tenth of a second of delay.

## 7. Testing (`scenarios.py`, `evaluate.py`)

A network can score well on pictures and still drive badly, because small errors add up when its own steering decides what it sees next. So the final grade comes from driving, not from pictures.

Each drive also runs with the simulator's right answers in place of the network. That separates the two halves. If both do badly, the controller is at fault. If only the network does badly, the vision is.

That comparison found a real problem. On the validation roads, the car cut corners by up to 61 cm even with the right answers, so more training would not have helped. Aiming at a nearer point on the path halved it. The test roads were run after that change, and nothing was changed afterwards.
